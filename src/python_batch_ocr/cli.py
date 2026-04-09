from __future__ import annotations

import argparse
import base64
import json
import os
import signal
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import pypdfium2 as pdfium
import requests
import yaml
from PIL import Image, ImageSequence

PROMPTS = {
    "text": "Text Recognition:",
    "table": "Table Recognition:",
    "figure": "Figure Recognition:",
}


@dataclass
class PageImage:
    index: int
    source_label: str
    png_path: Path


@dataclass
class OcrResult:
    content: str
    input_tokens: int | None
    output_tokens: int | None


def _to_png_path(dir_path: Path, index: int) -> Path:
    return dir_path / f"page_{index:04d}.png"


def pdf_to_png_pages(pdf_path: Path, out_dir: Path) -> list[PageImage]:
    pages: list[PageImage] = []
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        for i in range(len(doc)):
            page = doc[i]
            # scale=1 keeps page dimensions in PDF points (72 dpi equivalent),
            # preserving aspect and avoiding arbitrary resizing.
            pil_image = page.render(scale=1).to_pil()
            png_path = _to_png_path(out_dir, i + 1)
            pil_image.save(png_path, format="PNG")
            pages.append(PageImage(index=i + 1, source_label=f"page {i + 1}", png_path=png_path))
            page.close()
    finally:
        doc.close()
    return pages


def image_to_png_pages(image_path: Path, out_dir: Path) -> list[PageImage]:
    pages: list[PageImage] = []
    with Image.open(image_path) as image:
        frame_count = getattr(image, "n_frames", 1)
        if frame_count <= 1:
            png_path = _to_png_path(out_dir, 1)
            image.convert("RGB").save(png_path, format="PNG")
            pages.append(PageImage(index=1, source_label="image 1", png_path=png_path))
            return pages

        for i, frame in enumerate(ImageSequence.Iterator(image), start=1):
            png_path = _to_png_path(out_dir, i)
            frame.convert("RGB").save(png_path, format="PNG")
            pages.append(PageImage(index=i, source_label=f"frame {i}", png_path=png_path))

    return pages


def extract_pages_to_png(input_path: Path, out_dir: Path) -> list[PageImage]:
    if input_path.suffix.lower() == ".pdf":
        return pdf_to_png_pages(input_path, out_dir)
    return image_to_png_pages(input_path, out_dir)


def encode_png_base64(path: Path) -> str:
    with path.open("rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def ocr_one_page(
    *,
    endpoint: str,
    api_path: str,
    api_token: str | None,
    token_header: str,
    model: str,
    prompt: str,
    system_prompt: str | None,
    page_png: Path,
    timeout_seconds: int,
) -> OcrResult:
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append(
        {
            "role": "user",
            "content": prompt,
            "images": [encode_png_base64(page_png)],
        }
    )

    payload = {
        "model": model,
        "stream": False,
        "messages": messages,
    }

    headers: dict[str, str] = {}
    if api_token:
        if token_header.lower() == "authorization":
            headers["Authorization"] = f"Bearer {api_token}"
        else:
            headers[token_header] = api_token

    url = endpoint.rstrip("/") + "/" + api_path.lstrip("/")
    response = requests.post(url, json=payload, headers=headers, timeout=timeout_seconds)
    response.raise_for_status()
    body = response.json()

    message = body.get("message") or {}
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError(f"Unexpected API response shape: {json.dumps(body)[:600]}")

    # Ollama /api/chat: prompt_eval_count + eval_count.
    # OpenAI-compatible responses may expose usage.prompt_tokens/completion_tokens.
    input_tokens = body.get("prompt_eval_count")
    output_tokens = body.get("eval_count")
    usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
    if input_tokens is None:
        input_tokens = usage.get("prompt_tokens")
    if output_tokens is None:
        output_tokens = usage.get("completion_tokens")

    if not isinstance(input_tokens, int):
        input_tokens = None
    if not isinstance(output_tokens, int):
        output_tokens = None

    return OcrResult(content=content.strip(), input_tokens=input_tokens, output_tokens=output_tokens)


def build_markdown(page_results: Iterable[tuple[PageImage, str]], source_file: Path, model: str, prompt: str) -> str:
    lines: list[str] = []
    lines.append(f"# OCR Output: {source_file.name}")
    lines.append("")
    lines.append(f"- Model: `{model}`")
    lines.append(f"- Prompt: `{prompt}`")
    lines.append("")

    for page, content in page_results:
        lines.append(f"## {page.source_label.title()}")
        lines.append("")
        lines.append(content)
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def parse_args(argv: list[str]) -> tuple[argparse.Namespace, set[str]]:
    parser = argparse.ArgumentParser(
        prog="batch-ocr",
        description="Convert PDF/images into per-page PNGs, OCR each page with GLM/Ollama-compatible chat API, and write one Markdown file.",
    )
    parser.add_argument("--config", type=Path, default=Path("~/.lnxd/batch-ocr.yaml"), help="YAML config path (default: ~/.lnxd/batch-ocr.yaml)")
    parser.add_argument("input", type=Path, help="Path to PDF or image (supports multi-frame images where Pillow can decode frames)")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output markdown path (default: <input-stem>.md)")
    parser.add_argument("--model", default=None, help="Model name/tag")
    parser.add_argument("--endpoint", default=None, help="Base URL, e.g. http://127.0.0.1:11434")
    parser.add_argument("--api-path", default=None, help="Chat API path, e.g. /api/chat")
    parser.add_argument("--api-token", default=None, help="API token")
    parser.add_argument("--token-header", default=None, help="Token header key (default Authorization)")
    parser.add_argument("--mode", choices=["text", "table", "figure"], default=None, help="GLM-OCR prompt mode")
    parser.add_argument("--prompt", default=None, help="Custom prompt (overrides --mode). Ollama examples: Text Recognition:, Table Recognition:, Figure Recognition:")
    parser.add_argument("--system-prompt", default=None, help="Optional system prompt")
    parser.add_argument("--timeout", type=int, default=None, help="Per-page request timeout seconds")
    parser.add_argument("--pages-dir", type=Path, default=None, help="Keep extracted PNG pages in this directory (default: temporary dir removed after run)")
    parser.add_argument("--continue-on-error", action="store_true", help="Continue processing remaining pages if one page fails")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose progress logs")

    args = parser.parse_args(argv)
    provided = {opt for opt in vars(args).keys() if f"--{opt.replace('_', '-')}" in argv}
    return args, provided


def load_yaml_config(path: Path) -> dict[str, Any]:
    resolved = path.expanduser()
    if not resolved.exists():
        return {}
    with resolved.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a YAML mapping: {resolved}")
    return data


def merged_settings(args: argparse.Namespace, provided: set[str]) -> dict[str, Any]:
    cfg = load_yaml_config(args.config)
    defaults: dict[str, Any] = {
        "model": "glm-ocr:bf16",
        "endpoint": os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        "api_path": "/api/chat",
        "api_token": None,
        "token_header": "Authorization",
        "mode": "text",
        "prompt": None,
        "system_prompt": None,
        "timeout": 240,
        "pages_dir": None,
        "continue_on_error": False,
        "verbose": False,
    }

    settings = {**defaults, **cfg}

    for key in list(settings.keys()):
        if key in provided:
            settings[key] = getattr(args, key)

    if args.continue_on_error:
        settings["continue_on_error"] = True
    if args.verbose:
        settings["verbose"] = True
    if args.pages_dir is not None:
        settings["pages_dir"] = args.pages_dir

    return settings


def main(argv: list[str] | None = None) -> int:
    args, provided = parse_args(argv or sys.argv[1:])
    settings = merged_settings(args, provided)

    input_path: Path = args.input.expanduser().resolve()
    if not input_path.exists():
        print(f"error: input not found: {input_path}", file=sys.stderr)
        return 2

    output_path: Path = (args.output or input_path.with_suffix(".md")).expanduser().resolve()

    mode = str(settings["mode"])
    prompt = str(settings["prompt"]) if settings["prompt"] else PROMPTS[mode]
    model = str(settings["model"])
    endpoint = str(settings["endpoint"])
    api_path = str(settings["api_path"])
    api_token = str(settings["api_token"]) if settings["api_token"] else None
    token_header = str(settings["token_header"])
    system_prompt = str(settings["system_prompt"]) if settings["system_prompt"] else None
    timeout = int(settings["timeout"])
    verbose = bool(settings["verbose"])
    continue_on_error = bool(settings["continue_on_error"])

    temp_dir: tempfile.TemporaryDirectory[str] | None = None
    pages_dir: Path
    if settings["pages_dir"]:
        pages_dir = Path(settings["pages_dir"]).expanduser().resolve()
        pages_dir.mkdir(parents=True, exist_ok=True)
    else:
        temp_dir = tempfile.TemporaryDirectory(prefix="batch-ocr-pages-")
        pages_dir = Path(temp_dir.name)

    try:
        if verbose:
            print(f"[info] extracting pages from: {input_path}")
        pages = extract_pages_to_png(input_path, pages_dir)
        if not pages:
            print("error: no pages/frames extracted", file=sys.stderr)
            return 3

        if verbose:
            print(f"[info] spliced into {len(pages)} page(s)/frame(s)")
            print(f"[info] extracted page PNGs to {pages_dir}")

        results: list[tuple[PageImage, str]] = []
        total_input_tokens = 0
        total_output_tokens = 0
        has_any_input_tokens = False
        has_any_output_tokens = False
        total_elapsed_seconds = 0.0
        for page in pages:
            if verbose:
                print(f"[info] OCR {page.source_label} ({page.index}/{len(pages)}) using {model}")
            try:
                started = time.monotonic()
                ocr_result = ocr_one_page(
                    endpoint=endpoint,
                    api_path=api_path,
                    api_token=api_token,
                    token_header=token_header,
                    model=model,
                    prompt=prompt,
                    system_prompt=system_prompt,
                    page_png=page.png_path,
                    timeout_seconds=timeout,
                )
                elapsed = time.monotonic() - started
                total_elapsed_seconds += elapsed
            except Exception as exc:  # noqa: BLE001
                if not continue_on_error:
                    print(f"error: OCR failed on {page.source_label}: {exc}", file=sys.stderr)
                    return 4
                results.append((page, f"**OCR error on {page.source_label}:** `{exc}`"))
                continue

            page_input = ocr_result.input_tokens
            page_output = ocr_result.output_tokens
            if page_input is not None:
                total_input_tokens += page_input
                has_any_input_tokens = True
            if page_output is not None:
                total_output_tokens += page_output
                has_any_output_tokens = True

            if verbose:
                page_input_display = str(page_input) if page_input is not None else "n/a"
                page_output_display = str(page_output) if page_output is not None else "n/a"
                total_input_display = str(total_input_tokens) if has_any_input_tokens else "n/a"
                total_output_display = str(total_output_tokens) if has_any_output_tokens else "n/a"
                page_tps_display = "n/a"
                if page_output is not None and elapsed > 0:
                    page_tps_display = f"{(page_output / elapsed):.2f}"
                avg_tps_display = "n/a"
                if has_any_output_tokens and total_elapsed_seconds > 0:
                    avg_tps_display = f"{(total_output_tokens / total_elapsed_seconds):.2f}"
                print(
                    "[info] tokens "
                    f"page_in={page_input_display} page_out={page_output_display} "
                    f"total_in={total_input_display} total_out={total_output_display} "
                    f"page_tps={page_tps_display} avg_tps={avg_tps_display}"
                )

            results.append((page, ocr_result.content))

        markdown = build_markdown(results, input_path, model, prompt)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(markdown, encoding="utf-8")
        print(f"wrote markdown: {output_path}")

        if verbose:
            total_input_display = str(total_input_tokens) if has_any_input_tokens else "n/a"
            total_output_display = str(total_output_tokens) if has_any_output_tokens else "n/a"
            avg_tps_display = "n/a"
            if has_any_output_tokens and total_elapsed_seconds > 0:
                avg_tps_display = f"{(total_output_tokens / total_elapsed_seconds):.2f}"
            print(
                f"[info] final token tally input={total_input_display} output={total_output_display} "
                f"avg_tps={avg_tps_display}"
            )

        if settings["pages_dir"]:
            print(f"kept page PNGs: {pages_dir}")

    finally:
        if temp_dir is not None:
            temp_dir.cleanup()

    return 0


def _silent_interrupt_exit() -> None:
    # Best-effort: request hangup-style shutdown first, then force-kill.
    killer = threading.Timer(3.0, lambda: os.kill(os.getpid(), signal.SIGKILL))
    killer.daemon = True
    killer.start()
    try:
        os.kill(os.getpid(), signal.SIGHUP)
    except Exception:
        # If SIGHUP is not available/effective in this context, exit quietly.
        raise SystemExit(130)


def _handle_sigint(_signum: int, _frame: object) -> None:
    _silent_interrupt_exit()


if __name__ == "__main__":
    signal.signal(signal.SIGINT, _handle_sigint)
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        _silent_interrupt_exit()
