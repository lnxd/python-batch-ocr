from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import yaml

from .constants import DEFAULT_SUPPORTED_EXTENSIONS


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


def is_supported_extension(path: Path, supported: set[str]) -> bool:
    return path.suffix.lower() in supported


def validate_supported_extension(input_path: Path, supported: set[str]) -> None:
    if is_supported_extension(input_path, supported):
        return
    supported_list = ", ".join(sorted(supported))
    raise ValueError(
        f"Unsupported input extension: '{input_path.suffix or '(none)'}'. "
        f"Supported extensions: {supported_list}"
    )


def parse_extension_filter(raw: str | None, supported: set[str]) -> set[str] | None:
    if raw is None:
        return None
    parts = [p.strip().lower() for p in raw.split(",")]
    normalized: set[str] = set()
    invalid: list[str] = []
    for part in parts:
        if not part:
            continue
        ext = part if part.startswith(".") else f".{part}"
        if ext in supported:
            normalized.add(ext)
        else:
            invalid.append(part)

    if invalid:
        supported_list = ", ".join(sorted(supported))
        bad = ", ".join(invalid)
        raise ValueError(
            f"Unsupported value(s) in --extensions: {bad}. "
            f"Supported extensions: {supported_list}"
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
        "supported_extensions": None,
    }

    settings = {**defaults, **cfg}

    for key in list(settings.keys()):
        if key in provided:
            settings[key] = getattr(args, key)

    if isinstance(settings["supported_extensions"], list):
        settings["supported_extensions"] = {
            ext.lower() if ext.startswith(".") else f".{ext.lower()}"
            for ext in settings["supported_extensions"]
        }
    else:
        settings["supported_extensions"] = DEFAULT_SUPPORTED_EXTENSIONS

    return settings
