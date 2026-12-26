# python-batch-ocr

Batch OCR from PDFs and images using Ollama, outputting Markdown.

## Purpose

Converts PDF pages and image files into PNGs, sends each to an Ollama-compatible vision model (GLM-OCR by default), and writes the recognised text to a Markdown file per input. Supports single files or entire directories in one go.

## Installation

```bash
uv tool install "git+https://github.com/lnxd/python-batch-ocr.git"
```

Upgrade with `uv tool upgrade python-batch-ocr`. Requires Python 3.10 or newer.

## Quick start

Single file:

```bash
batch-ocr /path/to/document.pdf
```

Entire directory (recursive, verbose):

```bash
batch-ocr -rv /path/to/scans/
```

Dry run — see what would be processed without doing anything:

```bash
batch-ocr -d /path/to/scans/
```

## CLI reference

| Option | Description |
| --- | --- |
| `-i`, `--input` | Input path (alternative to positional arg) |
| `-o`, `--output` | Output Markdown path (single-file mode only) |
| `--config` | YAML config path (default: `~/.lnxd/batch-ocr.yaml`) |
| `--model` | Model name/tag |
| `--endpoint` | Base URL |
| `--mode` | OCR prompt mode: `text`, `table`, or `figure` |
| `--prompt` | Custom prompt (overrides `--mode`) |
| `--timeout` | Per-page request timeout in seconds |
| `--pages-dir` | Keep extracted PNGs in this directory |
| `-r`, `--recurse` | Recurse into subdirectories |
| `-e`, `--extensions` | Filter by extension, e.g. `pdf,png` |
| `-d`, `--dry-run` | Plan only — no writes, no OCR calls |
| `-n`, `--skip-non-english` | Skip files with non-ASCII letters in path |
| `--continue-on-error` | Keep going if a page fails (the file still counts as failed) |
| `-v`, `--verbose` | Verbose progress and token stats |

## Configuration

Copy `batch-ocr.example.yaml` to `~/.lnxd/batch-ocr.yaml` and customise. CLI flags override config values.

## Defaults

| Setting | Value |
| --- | --- |
| Model | `glm-ocr:bf16` |
| Endpoint | `http://127.0.0.1:11434` (or `OLLAMA_BASE_URL` env var) |
| API path | `/api/chat` |
| Mode | `text` |
| Timeout | 240 s |
| Output naming | `<input-stem>-ocr.md` |

## Notes and limitations

- Existing Markdown outputs are skipped automatically (won't re-OCR). Use `-o` to replace one.
- Outputs with failed pages are kept and reported as failed until you delete or replace them.
- Vector formats (SVG, EPS, etc.) require ImageMagick or cairosvg installed separately.
- Supported extensions are configurable via the YAML config file.
- Tested on Linux and macOS.
- Developed with assistance from AI coding tools.
