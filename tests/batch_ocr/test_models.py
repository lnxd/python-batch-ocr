from __future__ import annotations

from pathlib import Path

from batch_ocr.models import OcrResult, PageImage


class TestPageImage:
    def test_construction(self, tmp_path: Path):
        png = tmp_path / "page.png"
        page = PageImage(index=0, source_label="cover", png_path=png)
        assert page.index == 0
        assert page.source_label == "cover"
        assert page.png_path == png

    def test_field_access_with_fixture(self, sample_page: PageImage):
        assert sample_page.index == 1
        assert sample_page.source_label == "page 1"
        assert sample_page.png_path.name == "test.png"


class TestOcrResult:
    def test_construction_with_tokens(self):
        result = OcrResult(content="Hello", input_tokens=10, output_tokens=5)
        assert result.content == "Hello"
        assert result.input_tokens == 10
        assert result.output_tokens == 5

    def test_construction_with_none_tokens(self):
        result = OcrResult(content="data", input_tokens=None, output_tokens=None)
        assert result.content == "data"
        assert result.input_tokens is None
        assert result.output_tokens is None

    def test_fixture_values(self, sample_ocr_result: OcrResult):
        assert sample_ocr_result.content == "Hello world"
        assert sample_ocr_result.input_tokens == 100
        assert sample_ocr_result.output_tokens == 50
