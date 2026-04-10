from __future__ import annotations

from pathlib import Path

import pytest

from batch_ocr.cli import (
    _fmt,
    _fmt_tps,
    build_markdown,
    estimate_pdf_pages,
    find_existing_markdown_output,
    generated_markdown_path,
    has_non_english_letters,
    iter_input_files,
    main,
    process_one_file,
)
from batch_ocr.models import OcrResult, PageImage


# -- _fmt ------------------------------------------------------------------


class TestFmt:
    def test_none_returns_na(self):
        assert _fmt(None) == "n/a"

    def test_int_returns_string(self):
        assert _fmt(42) == "42"


# -- _fmt_tps --------------------------------------------------------------


class TestFmtTps:
    def test_none_tokens_returns_na(self):
        assert _fmt_tps(None, 1.0) == "n/a"

    def test_valid_tokens_and_seconds(self):
        assert _fmt_tps(100, 2.0) == "50.00"

    def test_zero_seconds_returns_na(self):
        assert _fmt_tps(100, 0.0) == "n/a"


# -- build_markdown ---------------------------------------------------------


class TestBuildMarkdown:
    def test_single_page(self):
        page = PageImage(1, "page 1", Path("x"))
        result = build_markdown([(page, "content here")])
        assert "## Page 1\n\ncontent here\n" == result

    def test_multiple_pages(self):
        pages = [
            (PageImage(1, "page 1", Path("a")), "first"),
            (PageImage(2, "page 2", Path("b")), "second"),
        ]
        result = build_markdown(pages)
        assert "## Page 1\n\nfirst\n\n## Page 2\n\nsecond\n" == result


# -- generated_markdown_path ------------------------------------------------


class TestGeneratedMarkdownPath:
    def test_pdf_to_ocr_md(self):
        assert generated_markdown_path(Path("/tmp/doc.pdf")) == Path("/tmp/doc-ocr.md")

    def test_png_to_ocr_md(self):
        assert generated_markdown_path(Path("/data/img.png")) == Path("/data/img-ocr.md")


# -- has_non_english_letters ------------------------------------------------


class TestHasNonEnglishLetters:
    def test_ascii_only(self):
        assert has_non_english_letters("hello") is False

    def test_accented_letter(self):
        assert has_non_english_letters("héllo") is True

    def test_hyphenated_ascii(self):
        assert has_non_english_letters("hello-world") is False

    def test_cjk_characters(self):
        assert has_non_english_letters("日本語") is True

    def test_dollar_sign(self):
        assert has_non_english_letters("$100") is False


# -- iter_input_files -------------------------------------------------------


class TestIterInputFiles:
    def test_flat_no_recurse(self, tmp_path: Path):
        (tmp_path / "a.pdf").touch()
        (tmp_path / "b.png").touch()
        sub = tmp_path / "sub"
        sub.mkdir()
        (sub / "c.pdf").touch()

        result = list(iter_input_files(tmp_path, recurse=False))
        names = [p.name for p in result]
        assert "a.pdf" in names
        assert "b.png" in names
        assert "c.pdf" not in names

    def test_recurse(self, tmp_path: Path):
        (tmp_path / "a.pdf").touch()
        sub = tmp_path / "sub"
        sub.mkdir()
        (sub / "c.pdf").touch()

        result = list(iter_input_files(tmp_path, recurse=True))
        names = [p.name for p in result]
        assert "a.pdf" in names
        assert "c.pdf" in names


# -- find_existing_markdown_output ------------------------------------------


class TestFindExistingMarkdownOutput:
    def test_ocr_md_exists(self, tmp_path: Path):
        src = tmp_path / "doc.pdf"
        src.touch()
        ocr_md = tmp_path / "doc-ocr.md"
        ocr_md.write_text("existing")
        assert find_existing_markdown_output(src) == ocr_md

    def test_plain_md_exists(self, tmp_path: Path):
        src = tmp_path / "doc.pdf"
        src.touch()
        plain_md = tmp_path / "doc.md"
        plain_md.write_text("existing")
        assert find_existing_markdown_output(src) == plain_md

    def test_nothing_exists(self, tmp_path: Path):
        src = tmp_path / "doc.pdf"
        src.touch()
        assert find_existing_markdown_output(src) is None


# -- estimate_pdf_pages -----------------------------------------------------


class TestEstimatePdfPages:
    def test_returns_page_count(self, mocker):
        mock_doc = mocker.MagicMock()
        mock_doc.__len__ = mocker.Mock(return_value=5)
        mocker.patch("batch_ocr.cli.pdfium.PdfDocument", return_value=mock_doc)

        assert estimate_pdf_pages(Path("/fake/doc.pdf")) == 5
        mock_doc.close.assert_called_once()


# -- process_one_file -------------------------------------------------------


class TestProcessOneFile:
    @pytest.fixture()
    def _common_kwargs(self):
        return {
            "model": "test-model",
            "prompt": "Text Recognition:",
            "endpoint": "http://localhost:11434",
            "api_path": "/api/chat",
            "api_token": None,
            "token_header": "Authorization",
            "system_prompt": None,
            "timeout": 30,
            "verbose": False,
            "continue_on_error": False,
            "pages_dir": None,
        }

    def test_happy_path(self, mocker, tmp_path, tmp_png, _common_kwargs):
        input_file = tmp_path / "input.pdf"
        input_file.touch()
        output_file = tmp_path / "output.md"

        page = PageImage(1, "page 1", tmp_png)
        mocker.patch(
            "batch_ocr.cli.extract_pages_to_png",
            return_value=[page],
        )
        mocker.patch(
            "batch_ocr.cli.ocr_one_page",
            return_value=OcrResult(content="text", input_tokens=10, output_tokens=20),
        )

        rc = process_one_file(
            input_path=input_file, output_path=output_file, **_common_kwargs
        )
        assert rc == 0
        assert output_file.exists()
        content = output_file.read_text()
        assert "## Page 1" in content
        assert "text" in content

    def test_extraction_failure(self, mocker, tmp_path, _common_kwargs):
        input_file = tmp_path / "input.pdf"
        input_file.touch()
        output_file = tmp_path / "output.md"

        mocker.patch(
            "batch_ocr.cli.extract_pages_to_png",
            side_effect=RuntimeError("conversion failed"),
        )

        rc = process_one_file(
            input_path=input_file, output_path=output_file, **_common_kwargs
        )
        assert rc == 3

    def test_ocr_failure_without_continue(self, mocker, tmp_path, tmp_png, _common_kwargs):
        input_file = tmp_path / "input.pdf"
        input_file.touch()
        output_file = tmp_path / "output.md"

        page = PageImage(1, "page 1", tmp_png)
        mocker.patch(
            "batch_ocr.cli.extract_pages_to_png",
            return_value=[page],
        )
        mocker.patch(
            "batch_ocr.cli.ocr_one_page",
            side_effect=RuntimeError("ocr broke"),
        )

        rc = process_one_file(
            input_path=input_file, output_path=output_file, **_common_kwargs
        )
        assert rc == 4

    def test_ocr_failure_with_continue_on_error(
        self, mocker, tmp_path, tmp_png, _common_kwargs
    ):
        input_file = tmp_path / "input.pdf"
        input_file.touch()
        output_file = tmp_path / "output.md"

        page = PageImage(1, "page 1", tmp_png)
        mocker.patch(
            "batch_ocr.cli.extract_pages_to_png",
            return_value=[page],
        )
        mocker.patch(
            "batch_ocr.cli.ocr_one_page",
            side_effect=RuntimeError("ocr broke"),
        )

        _common_kwargs["continue_on_error"] = True
        rc = process_one_file(
            input_path=input_file, output_path=output_file, **_common_kwargs
        )
        assert rc == 0
        assert output_file.exists()
        content = output_file.read_text()
        assert "OCR error" in content


# -- main() ----------------------------------------------------------------


_SETTINGS_DEFAULTS = {
    "model": "test",
    "endpoint": "http://localhost:11434",
    "api_path": "/api/chat",
    "api_token": None,
    "token_header": "Authorization",
    "mode": "text",
    "prompt": None,
    "system_prompt": None,
    "timeout": 30,
    "pages_dir": None,
    "recurse": False,
    "dry_run": False,
    "skip_non_english": False,
    "extensions": None,
    "continue_on_error": False,
    "verbose": False,
    "supported_extensions": {".pdf", ".png", ".jpg"},
}


class TestMain:
    def test_no_input_returns_2(self, tmp_path, mocker):
        cfg = str(tmp_path / "cfg.yaml")
        rc = main(["--config", cfg])
        assert rc == 2

    def test_missing_input_file_returns_2(self, tmp_path, mocker):
        cfg = str(tmp_path / "cfg.yaml")
        mocker.patch("batch_ocr.cli.merged_settings", return_value=_SETTINGS_DEFAULTS)
        rc = main(["--config", cfg, str(tmp_path / "nonexistent.pdf")])
        assert rc == 2

    def test_dry_run_single_file(self, tmp_path, mocker):
        cfg = str(tmp_path / "cfg.yaml")
        pdf_file = tmp_path / "doc.pdf"
        pdf_file.touch()

        settings = {**_SETTINGS_DEFAULTS, "dry_run": True}
        mocker.patch("batch_ocr.cli.merged_settings", return_value=settings)
        mocker.patch("batch_ocr.cli.estimate_pdf_pages", return_value=3)

        rc = main(["--config", cfg, str(pdf_file), "-d"])
        assert rc == 0

    def test_directory_mode(self, tmp_path, mocker):
        cfg = str(tmp_path / "cfg.yaml")
        input_dir = tmp_path / "docs"
        input_dir.mkdir()
        (input_dir / "a.png").touch()
        (input_dir / "b.png").touch()

        mocker.patch("batch_ocr.cli.merged_settings", return_value=_SETTINGS_DEFAULTS)
        mock_process = mocker.patch("batch_ocr.cli.process_one_file", return_value=0)

        rc = main(["--config", cfg, str(input_dir)])
        assert rc == 0
        assert mock_process.call_count == 2
