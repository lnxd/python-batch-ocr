from __future__ import annotations

import os
import signal
import sys
import tempfile
import threading
import time
import unicodedata
from pathlib import Path
from typing import Iterable

import pypdfium2 as pdfium
import requests

from .client import ocr_one_page
from .config import (
    is_supported_extension,
    merged_settings,
    parse_args,
    parse_extension_filter,
    resolve_input_path,
    validate_supported_extension,
)
from .constants import PROMPTS
from .convert import extract_pages_to_png
from .models import PageImage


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
        except Exception as exc:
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
                except Exception as exc:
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
    supported_extensions: set[str] = settings["supported_extensions"]
    try:
        extension_filter = parse_extension_filter(settings["extensions"], supported_extensions)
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
            validate_supported_extension(input_path, supported_extensions)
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
                except Exception as exc:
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

        if not is_supported_extension(src, supported_extensions):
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
                except Exception as exc:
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
