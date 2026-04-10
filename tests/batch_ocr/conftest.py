from __future__ import annotations

from pathlib import Path

import pytest

from batch_ocr.models import OcrResult, PageImage


@pytest.fixture()
def tmp_png(tmp_path: Path) -> Path:
    """Create a minimal valid 1x1 white PNG for testing."""
    import struct
    import zlib

    path = tmp_path / "test.png"
    # Minimal 1x1 RGBA PNG
    raw = b"\x00\xff\xff\xff\xff"
    compressed = zlib.compress(raw)

    def chunk(ctype: bytes, data: bytes) -> bytes:
        c = ctype + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0)
    buf = b"\x89PNG\r\n\x1a\n"
    buf += chunk(b"IHDR", ihdr)
    buf += chunk(b"IDAT", compressed)
    buf += chunk(b"IEND", b"")
    path.write_bytes(buf)
    return path


@pytest.fixture()
def sample_page(tmp_png: Path) -> PageImage:
    return PageImage(index=1, source_label="page 1", png_path=tmp_png)


@pytest.fixture()
def sample_ocr_result() -> OcrResult:
    return OcrResult(content="Hello world", input_tokens=100, output_tokens=50)
