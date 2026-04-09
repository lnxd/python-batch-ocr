from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import pypdfium2 as pdfium
import requests
import yaml
from PIL import Image, ImageSequence, UnidentifiedImageError

PROMPTS = {
    "text": "Text Recognition:",
    "table": "Table Recognition:",
    "figure": "Figure Recognition:",
}

SUPPORTED_EXTENSIONS = {
    # documents / vector
    ".pdf",
    ".svg",
    ".svgz",
    ".eps",
    ".ps",
    ".ai",
    ".wmf",
    ".emf",
    # raster
    ".png",
    ".apng",
    ".jpg",
    ".jpeg",
    ".jpe",
    ".jfif",
    ".gif",
    ".bmp",
    ".dib",
    ".tif",
    ".tiff",
    ".webp",
    ".avif",
    ".heic",
    ".heif",
    ".jp2",
    ".j2k",
    ".jpf",
    ".jpx",
    ".jpm",
    ".mj2",
    ".ppm",
    ".pgm",
    ".pbm",
    ".pnm",
    ".tga",
    ".dds",
    ".ico",
    ".icns",
    ".hdr",
    ".exr",
}

VECTOR_EXTENSIONS = {".svg", ".svgz", ".eps", ".ps", ".ai", ".wmf", ".emf"}


def vector_dependency_help(include_cairosvg: bool) -> str:
    lines = [
        "Vector conversion dependency missing.",
        "Install ImageMagick (recommended fallback converter):",
        "- macOS (Homebrew): brew install imagemagick",
        "- Linux (Debian/Ubuntu): sudo apt-get update && sudo apt-get install -y imagemagick",
    ]
    if include_cairosvg:
        lines.extend(
            [
                "Optional SVG-native path (for .svg/.svgz):",
                "- Install cairo libs then cairosvg:",
                "  - macOS: brew install cairo && uv pip install cairosvg",
                "  - Linux (Debian/Ubuntu): sudo apt-get install -y libcairo2 && uv pip install cairosvg",
            ]
        )
    return "\n".join(lines)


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
            pages.append(
                PageImage(index=i + 1, source_label=f"page {i + 1}", png_path=png_path)
            )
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
            if image_path.suffix.lower() == ".png":
                shutil.copy2(image_path, png_path)
            else:
                image.convert("RGBA").save(png_path, format="PNG")
            pages.append(PageImage(index=1, source_label="image 1", png_path=png_path))
            return pages

        for i, frame in enumerate(ImageSequence.Iterator(image), start=1):
            png_path = _to_png_path(out_dir, i)
            frame.convert("RGBA").save(png_path, format="PNG")
            pages.append(
                PageImage(index=i, source_label=f"frame {i}", png_path=png_path)
            )

    return pages


def _list_extracted_pngs(out_dir: Path) -> list[Path]:
    return sorted(out_dir.glob("page_*.png"))


def _convert_svg_to_png(image_path: Path, out_dir: Path) -> list[PageImage]:
    try:
        from cairosvg import svg2png  # optional dependency
    except Exception as exc:
        raise RuntimeError(f"cairosvg unavailable: {exc}") from exc
    png_path = _to_png_path(out_dir, 1)
    svg2png(url=str(image_path), write_to=str(png_path))
    return [PageImage(index=1, source_label="image 1", png_path=png_path)]


def _convert_with_imagemagick(image_path: Path, out_dir: Path) -> list[PageImage]:
    # Avoid mixing stale prior outputs with current conversion results.
    for stale in out_dir.glob("page_*.png"):
        stale.unlink(missing_ok=True)

    magick_bin = shutil.which("magick")
    if magick_bin:
        cmd = [magick_bin, str(image_path), "-coalesce", str(out_dir / "page_%04d.png")]
    else:
        convert_bin = shutil.which("convert")
        if not convert_bin:
            include_cairosvg = image_path.suffix.lower() in {".svg", ".svgz"}
            raise RuntimeError(
                vector_dependency_help(include_cairosvg=include_cairosvg)
            )
        cmd = [
            convert_bin,
            str(image_path),
            "-coalesce",
            str(out_dir / "page_%04d.png"),
        ]

    subprocess.run(
        cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    files = _list_extracted_pngs(out_dir)
    if not files:
        raise RuntimeError("ImageMagick conversion produced no PNG pages.")

    pages: list[PageImage] = []
    for i, file_path in enumerate(files, start=1):
        # ImageMagick emits page_0000.png, page_0001.png, ... by default.
        stem_tail = file_path.stem.split("_")[-1]
        if stem_tail.isdigit():
            page_num = int(stem_tail) + 1
        else:
            page_num = i
        pages.append(
            PageImage(
                index=page_num, source_label=f"frame {page_num}", png_path=file_path
            )
        )
    return pages


def extract_pages_to_png(input_path: Path, out_dir: Path) -> list[PageImage]:
    if input_path.suffix.lower() == ".pdf":
        return pdf_to_png_pages(input_path, out_dir)
    suffix = input_path.suffix.lower()
    if suffix in {".svg", ".svgz"}:
        try:
            return _convert_svg_to_png(input_path, out_dir)
        except Exception:
            return _convert_with_imagemagick(input_path, out_dir)

    try:
        return image_to_png_pages(input_path, out_dir)
    except (UnidentifiedImageError, OSError):
        # Fallback for formats Pillow can't decode but external converters can.
        if (
            suffix in VECTOR_EXTENSIONS
            and shutil.which("magick") is None
            and shutil.which("convert") is None
        ):
            raise RuntimeError(
                vector_dependency_help(include_cairosvg=suffix in {".svg", ".svgz"})
            )
        return _convert_with_imagemagick(input_path, out_dir)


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
    session: requests.Session,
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
    response = session.post(url, json=payload, headers=headers, timeout=timeout_seconds)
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

    return OcrResult(
        content=content.strip(), input_tokens=input_tokens, output_tokens=output_tokens
    )


def build_markdown(page_results: Iterable[tuple[PageImage, str]]) -> str:
    lines: list[str] = []

    for page, content in page_results:
        lines.append(f"## {page.source_label.title()}")
        lines.append("")
        lines.append(content)
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def generated_markdown_path(src: Path) -> Path:
    return src.with_name(f"{src.stem}-ocr.md")


def _action_present_in_argv(action: argparse.Action, argv: list[str]) -> bool:
    for opt in action.option_strings:
        if opt.startswith("--"):
            if any(tok == opt or tok.startswith(f"{opt}=") for tok in argv):
                return True
            continue

        # Short option exact match (e.g. `-v`)
        if opt in argv:
            return True
        # Combined short flags (e.g. `-rv`, `-vr`)
        flag_char = opt[1:] if len(opt) == 2 else ""
        if flag_char and any(
            tok.startswith("-")
            and not tok.startswith("--")
            and len(tok) > 2
            and flag_char in tok[1:]
            for tok in argv
        ):
            return True
    return False


def parse_args(argv: list[str]) -> tuple[argparse.Namespace, set[str]]:
    parser = argparse.ArgumentParser(
        prog="batch-ocr",
        description="Convert PDF/images into per-page PNGs, OCR each page with GLM/Ollama-compatible chat API, and write one Markdown file.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("~/.lnxd/batch-ocr.yaml"),
        help="YAML config path (default: ~/.lnxd/batch-ocr.yaml)",
    )
    parser.add_argument("input", nargs="?", type=Path, help="Path to PDF/image")
    parser.add_argument(
        "-i",
        "--input",
        dest="input_opt",
        type=Path,
        default=None,
        help="Path to PDF/image (alias for positional input)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output markdown path (default: <input-stem>-ocr.md)",
    )
    parser.add_argument("--model", default=None, help="Model name/tag")
    parser.add_argument(
        "--endpoint", default=None, help="Base URL, e.g. http://127.0.0.1:11434"
    )
    parser.add_argument(
        "--api-path", default=None, help="Chat API path, e.g. /api/chat"
    )
    parser.add_argument("--api-token", default=None, help="API token")
    parser.add_argument(
        "--token-header", default=None, help="Token header key (default Authorization)"
    )
    parser.add_argument(
        "--mode",
        choices=["text", "table", "figure"],
        default=None,
        help="GLM-OCR prompt mode",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Custom prompt (overrides --mode). Ollama examples: Text Recognition:, Table Recognition:, Figure Recognition:",
    )
    parser.add_argument("--system-prompt", default=None, help="Optional system prompt")
    parser.add_argument(
        "--timeout", type=int, default=None, help="Per-page request timeout seconds"
    )
    parser.add_argument(
        "--pages-dir",
        type=Path,
        default=None,
        help="Keep extracted PNG pages in this directory (default: temporary dir removed after run)",
    )
    parser.add_argument(
        "-r",
        "--recurse",
        action="store_true",
        help="When INPUT is a directory, recurse into subdirectories",
    )
    parser.add_argument(
        "-e",
        "--extensions",
        default=None,
        help=(
            "Directory mode only. Comma-separated extension filter, e.g. "
            "'pdf,png' or '.pdf,.png'. Case-insensitive."
        ),
    )
    parser.add_argument(
        "-d",
        "--dry-run",
        action="store_true",
        help="Plan-only mode: no file writes, no page splits, no OCR calls",
    )
    parser.add_argument(
        "-n",
        "--skip-non-english",
        action="store_true",
        help=(
            "Skip files whose relative path contains non-ASCII letters "
            "(symbols are allowed)"
        ),
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue processing remaining pages if one page fails",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Verbose progress logs"
    )

    args = parser.parse_args(argv)
    provided = {
        action.dest
        for action in parser._actions
        if action.option_strings and _action_present_in_argv(action, argv)
    }
    return args, provided


def resolve_input_path(args: argparse.Namespace) -> Path:
    if args.input_opt is not None and args.input is not None:
        raise ValueError("Provide either positional INPUT or -i/--input, not both.")
    input_candidate = args.input_opt or args.input
    if input_candidate is None:
        raise ValueError("No input provided. Use positional INPUT or -i/--input.")
    return input_candidate.expanduser().resolve()


def is_supported_extension(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


def validate_supported_extension(input_path: Path) -> None:
    if is_supported_extension(input_path):
        return
    supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
    raise ValueError(
        f"Unsupported input extension: '{input_path.suffix or '(none)'}'. "
        f"Supported extensions: {supported}"
    )


def parse_extension_filter(raw: str | None) -> set[str] | None:
    if raw is None:
        return None
    parts = [p.strip().lower() for p in raw.split(",")]
    normalized: set[str] = set()
    invalid: list[str] = []
    for part in parts:
        if not part:
            continue
        ext = part if part.startswith(".") else f".{part}"
        if ext in SUPPORTED_EXTENSIONS:
            normalized.add(ext)
        else:
            invalid.append(part)

    if invalid:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        bad = ", ".join(invalid)
        raise ValueError(
            f"Unsupported value(s) in --extensions: {bad}. "
            f"Supported extensions: {supported}"
        )
    if not normalized:
        raise ValueError("--extensions did not include any usable extension values")
    return normalized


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
        "recurse": False,
        "dry_run": False,
        "skip_non_english": False,
        "extensions": None,
        "continue_on_error": False,
        "verbose": False,
    }

    settings = {**defaults, **cfg}

    for key in list(settings.keys()):
        if key in provided:
            settings[key] = getattr(args, key)

    return settings


def process_one_file(
    *,
    input_path: Path,
    output_path: Path,
    model: str,
    prompt: str,
    endpoint: str,
    api_path: str,
    api_token: str | None,
    token_header: str,
    system_prompt: str | None,
    timeout: int,
    verbose: bool,
    continue_on_error: bool,
    pages_dir: Path | None,
) -> int:
    temp_dir: tempfile.TemporaryDirectory[str] | None = None
    local_pages_dir: Path
    if pages_dir:
        local_pages_dir = pages_dir.expanduser().resolve()
        local_pages_dir.mkdir(parents=True, exist_ok=True)
    else:
        temp_dir = tempfile.TemporaryDirectory(prefix="batch-ocr-pages-")
        local_pages_dir = Path(temp_dir.name)

    try:
        if verbose:
            print(f"[info] extracting pages from: {input_path}")
        try:
            pages = extract_pages_to_png(input_path, local_pages_dir)
        except Exception as exc:  # noqa: BLE001
            print(
                f"error: failed to convert input to PNG pages: {exc}", file=sys.stderr
            )
            return 3
        if not pages:
            print("error: no pages/frames extracted", file=sys.stderr)
            return 3

        if verbose:
            print(f"[info] spliced into {len(pages)} page(s)/frame(s)")
            print(f"[info] extracted page PNGs to {local_pages_dir}")

        results: list[tuple[PageImage, str]] = []
        total_input_tokens = 0
        total_output_tokens = 0
        has_any_input_tokens = False
        has_any_output_tokens = False
        total_elapsed_seconds = 0.0
        with requests.Session() as session:
            for page in pages:
                if verbose:
                    print(
                        f"[info] OCR {page.source_label} ({page.index}/{len(pages)}) using {model}"
                    )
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
                        session=session,
                    )
                    elapsed = time.monotonic() - started
                    total_elapsed_seconds += elapsed
                except Exception as exc:  # noqa: BLE001
                    if not continue_on_error:
                        print(
                            f"error: OCR failed on {page.source_label}: {exc}",
                            file=sys.stderr,
                        )
                        return 4
                    results.append(
                        (page, f"**OCR error on {page.source_label}:** `{exc}`")
                    )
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
                    page_input_display = (
                        str(page_input) if page_input is not None else "n/a"
                    )
                    page_output_display = (
                        str(page_output) if page_output is not None else "n/a"
                    )
                    total_input_display = (
                        str(total_input_tokens) if has_any_input_tokens else "n/a"
                    )
                    total_output_display = (
                        str(total_output_tokens) if has_any_output_tokens else "n/a"
                    )
                    page_tps_display = "n/a"
                    if page_output is not None and elapsed > 0:
                        page_tps_display = f"{(page_output / elapsed):.2f}"
                    avg_tps_display = "n/a"
                    if has_any_output_tokens and total_elapsed_seconds > 0:
                        avg_tps_display = (
                            f"{(total_output_tokens / total_elapsed_seconds):.2f}"
                        )
                    print(
                        "[info] tokens "
                        f"page_in={page_input_display} page_out={page_output_display} "
                        f"total_in={total_input_display} total_out={total_output_display} "
                        f"page_tps={page_tps_display} avg_tps={avg_tps_display}"
                    )

                results.append((page, ocr_result.content))

        markdown = build_markdown(results)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(markdown, encoding="utf-8")
        print(f"wrote markdown: {output_path}")

        if verbose:
            total_input_display = (
                str(total_input_tokens) if has_any_input_tokens else "n/a"
            )
            total_output_display = (
                str(total_output_tokens) if has_any_output_tokens else "n/a"
            )
            avg_tps_display = "n/a"
            if has_any_output_tokens and total_elapsed_seconds > 0:
                avg_tps_display = f"{(total_output_tokens / total_elapsed_seconds):.2f}"
            print(
                f"[info] final token tally input={total_input_display} output={total_output_display} "
                f"avg_tps={avg_tps_display}"
            )

        if pages_dir:
            print(f"kept page PNGs: {local_pages_dir}")

    finally:
        if temp_dir is not None:
            temp_dir.cleanup()

    return 0


def iter_input_files(root: Path, recurse: bool) -> Iterable[Path]:
    if recurse:
        yield from (p for p in sorted(root.rglob("*")) if p.is_file())
    else:
        yield from (p for p in sorted(root.iterdir()) if p.is_file())


def find_existing_markdown_output(src: Path) -> Path | None:
    candidates = [
        generated_markdown_path(src),
        src.with_suffix(".md"),
        src.with_name(f"{src.stem}-ocr-en.md"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def estimate_pdf_pages(path: Path) -> int:
    doc = pdfium.PdfDocument(str(path))
    try:
        return len(doc)
    finally:
        doc.close()


def has_non_english_letters(path_fragment: str) -> bool:
    for ch in path_fragment:
        if ord(ch) <= 127:
            continue
        # Skip symbols/punctuation; only treat letters as non-English blockers.
        if unicodedata.category(ch).startswith("L"):
            return True
    return False


def main(argv: list[str] | None = None) -> int:
    signal.signal(signal.SIGINT, _handle_sigint)
    args, provided = parse_args(argv or sys.argv[1:])
    settings = merged_settings(args, provided)

    try:
        input_path = resolve_input_path(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if not input_path.exists():
        print(f"error: input not found: {input_path}", file=sys.stderr)
        return 2

    prompt = (
        str(settings["prompt"])
        if settings["prompt"]
        else PROMPTS[str(settings["mode"])]
    )
    model = str(settings["model"])
    endpoint = str(settings["endpoint"])
    api_path = str(settings["api_path"])
    api_token = str(settings["api_token"]) if settings["api_token"] else None
    token_header = str(settings["token_header"])
    system_prompt = (
        str(settings["system_prompt"]) if settings["system_prompt"] else None
    )
    timeout = int(settings["timeout"])
    verbose = bool(settings["verbose"])
    continue_on_error = bool(settings["continue_on_error"])
    recurse = bool(settings["recurse"])
    dry_run = bool(settings["dry_run"])
    skip_non_english = bool(settings["skip_non_english"])
    try:
        extension_filter = parse_extension_filter(settings["extensions"])
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    configured_pages_dir = (
        Path(settings["pages_dir"]).expanduser().resolve()
        if settings["pages_dir"]
        else None
    )

    if input_path.is_file():
        if skip_non_english and has_non_english_letters(input_path.name):
            return 0
        try:
            validate_supported_extension(input_path)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        output_path: Path = (
            (args.output or generated_markdown_path(input_path)).expanduser().resolve()
        )
        if extension_filter is not None and verbose:
            print(
                "[info] --extensions is directory-only; ignoring for single-file input"
            )
        if dry_run:
            ext = input_path.suffix.lower()
            print(f"[would-process] {input_path} -> {output_path}")
            print("Would process:")
            print("Total files: 1")
            print(f"{ext}: 1")
            if ext == ".pdf":
                try:
                    print(f".pdf pages: {estimate_pdf_pages(input_path)}")
                except Exception as exc:  # noqa: BLE001
                    print(
                        f"[warn] failed to estimate PDF pages for {input_path}: {exc}"
                    )
            return 0
        return process_one_file(
            input_path=input_path,
            output_path=output_path,
            model=model,
            prompt=prompt,
            endpoint=endpoint,
            api_path=api_path,
            api_token=api_token,
            token_header=token_header,
            system_prompt=system_prompt,
            timeout=timeout,
            verbose=verbose,
            continue_on_error=continue_on_error,
            pages_dir=configured_pages_dir,
        )

    if not input_path.is_dir():
        print(
            f"error: input path is neither file nor directory: {input_path}",
            file=sys.stderr,
        )
        return 2

    if args.output is not None:
        print(
            "error: --output/-o is only valid when INPUT is a single file",
            file=sys.stderr,
        )
        return 2

    candidates = list(iter_input_files(input_path, recurse=recurse))
    generated = 0
    skipped_existing = 0
    skipped_unsupported = 0
    skipped_non_english = 0
    failed = 0
    ext_counts: dict[str, int] = {}
    pdf_pages_total = 0

    for src in candidates:
        rel = src.relative_to(input_path)

        if skip_non_english and has_non_english_letters(rel.as_posix()):
            skipped_non_english += 1
            continue

        if src.suffix.lower() == ".md":
            if dry_run or verbose:
                print(f"[skip] markdown source file: {src}")
            continue

        if extension_filter is not None and src.suffix.lower() not in extension_filter:
            skipped_unsupported += 1
            continue

        if not is_supported_extension(src):
            skipped_unsupported += 1
            if verbose:
                print(f"[skip] unsupported extension: {src}")
            continue

        out_md = generated_markdown_path(src)
        existing_md = find_existing_markdown_output(src)
        if existing_md is not None:
            skipped_existing += 1
            if dry_run or verbose:
                print(f"[skip] markdown exists: {existing_md}")
            continue

        if dry_run:
            ext = src.suffix.lower()
            ext_counts[ext] = ext_counts.get(ext, 0) + 1
            print(f"[would-process] {src} -> {out_md}")
            if ext == ".pdf":
                try:
                    pdf_pages_total += estimate_pdf_pages(src)
                except Exception as exc:  # noqa: BLE001
                    print(f"[warn] failed to estimate PDF pages for {src}: {exc}")
            continue

        file_pages_dir: Path | None = None
        if configured_pages_dir is not None:
            rel = src.relative_to(input_path)
            file_pages_dir = configured_pages_dir / rel.parent / rel.stem

        exit_code = process_one_file(
            input_path=src,
            output_path=out_md,
            model=model,
            prompt=prompt,
            endpoint=endpoint,
            api_path=api_path,
            api_token=api_token,
            token_header=token_header,
            system_prompt=system_prompt,
            timeout=timeout,
            verbose=verbose,
            continue_on_error=continue_on_error,
            pages_dir=file_pages_dir,
        )
        if exit_code == 0:
            generated += 1
        else:
            failed += 1
            if verbose:
                print(f"[skip] failed processing {src} (exit={exit_code})")

    if dry_run:
        total_would_process = sum(ext_counts.values())
        print("Would process:")
        print(f"Total files: {total_would_process}")
        for ext in sorted(ext_counts.keys()):
            if ext_counts[ext] > 0:
                print(f"{ext}: {ext_counts[ext]}")
        if pdf_pages_total > 0:
            print(f".pdf pages: {pdf_pages_total}")
        print(
            f"Dry-run summary: skipped_existing={skipped_existing} "
            f"skipped_unsupported={skipped_unsupported} "
            f"skipped_non_english={skipped_non_english}"
        )
        return 0

    print(
        f"done: generated={generated} skipped_existing={skipped_existing} "
        f"skipped_unsupported={skipped_unsupported} "
        f"skipped_non_english={skipped_non_english} failed={failed}"
    )
    return 0 if failed == 0 else 5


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
