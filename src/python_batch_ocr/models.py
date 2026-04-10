from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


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
