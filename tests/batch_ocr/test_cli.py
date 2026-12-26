from __future__ import annotations

from pathlib import Path

import pytest

from batch_ocr.cli import (
    _fmt,
    _fmt_tps,
    _handle_sigint,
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
        assert rc == 4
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


# -- process_one_file verbose / pages_dir ------------------------------------


class TestProcessOneFileVerbose:
    @pytest.fixture()
    def _verbose_kwargs(self):
        return {
            "model": "test-model",
            "prompt": "Text Recognition:",
            "endpoint": "http://localhost:11434",
            "api_path": "/api/chat",
            "api_token": None,
            "token_header": "Authorization",
            "system_prompt": None,
            "timeout": 30,
            "verbose": True,
            "continue_on_error": False,
            "pages_dir": None,
        }

    def test_verbose_prints_progress(self, mocker, tmp_path, tmp_png, _verbose_kwargs, capsys):
        input_file = tmp_path / "input.pdf"
        input_file.touch()
        output_file = tmp_path / "output.md"

        page = PageImage(1, "page 1", tmp_png)
        mocker.patch("batch_ocr.cli.extract_pages_to_png", return_value=[page])
        mocker.patch(
            "batch_ocr.cli.ocr_one_page",
            return_value=OcrResult(content="text", input_tokens=10, output_tokens=20),
        )

        rc = process_one_file(input_path=input_file, output_path=output_file, **_verbose_kwargs)
        assert rc == 0
        captured = capsys.readouterr().out
        assert "[info] extracting pages from:" in captured
        assert "[info] spliced into 1 page(s)" in captured
        assert "[info] OCR page 1" in captured
        assert "[info] tokens" in captured
        assert "[info] final token tally" in captured

    def test_keeps_pages_dir(self, mocker, tmp_path, tmp_png, _verbose_kwargs, capsys):
        input_file = tmp_path / "input.pdf"
        input_file.touch()
        output_file = tmp_path / "output.md"
        pages_dir = tmp_path / "kept_pages"

        page = PageImage(1, "page 1", tmp_png)
        mocker.patch("batch_ocr.cli.extract_pages_to_png", return_value=[page])
        mocker.patch(
            "batch_ocr.cli.ocr_one_page",
            return_value=OcrResult(content="text", input_tokens=10, output_tokens=20),
        )

        _verbose_kwargs["pages_dir"] = pages_dir
        rc = process_one_file(input_path=input_file, output_path=output_file, **_verbose_kwargs)
        assert rc == 0
        assert pages_dir.exists()
        captured = capsys.readouterr().out
        assert "kept page PNGs:" in captured


# -- main() extended branches ------------------------------------------------


class TestMainExtended:
    def test_unsupported_extension_returns_2(self, tmp_path, mocker):
        cfg = str(tmp_path / "cfg.yaml")
        txt_file = tmp_path / "doc.txt"
        txt_file.touch()
        mocker.patch("batch_ocr.cli.merged_settings", return_value=_SETTINGS_DEFAULTS)
        rc = main(["--config", cfg, str(txt_file)])
        assert rc == 2

    def test_skip_non_english_single_file(self, tmp_path, mocker):
        cfg = str(tmp_path / "cfg.yaml")
        jp_file = tmp_path / "\u65e5\u672c\u8a9e.pdf"
        jp_file.touch()
        settings = {**_SETTINGS_DEFAULTS, "skip_non_english": True}
        mocker.patch("batch_ocr.cli.merged_settings", return_value=settings)
        rc = main(["--config", cfg, str(jp_file)])
        assert rc == 0

    def test_not_file_or_dir_returns_2(self, tmp_path, mocker):
        cfg = str(tmp_path / "cfg.yaml")
        mock_path = mocker.MagicMock()
        mock_path.exists.return_value = True
        mock_path.is_file.return_value = False
        mock_path.is_dir.return_value = False
        mock_path.name = "thing"
        mocker.patch("batch_ocr.cli.resolve_input_path", return_value=mock_path)
        mocker.patch("batch_ocr.cli.merged_settings", return_value=_SETTINGS_DEFAULTS)
        rc = main(["--config", cfg, "dummy"])
        assert rc == 2

    def test_output_flag_with_directory_returns_2(self, tmp_path, mocker):
        cfg = str(tmp_path / "cfg.yaml")
        input_dir = tmp_path / "docs"
        input_dir.mkdir()
        mocker.patch("batch_ocr.cli.merged_settings", return_value=_SETTINGS_DEFAULTS)
        rc = main(["--config", cfg, str(input_dir), "-o", str(tmp_path / "out.md")])
        assert rc == 2

    def test_directory_mode_skips_non_english(self, tmp_path, mocker, capsys):
        cfg = str(tmp_path / "cfg.yaml")
        input_dir = tmp_path / "docs"
        input_dir.mkdir()
        (input_dir / "\u65e5\u672c\u8a9e.png").touch()
        (input_dir / "english.png").touch()
        settings = {**_SETTINGS_DEFAULTS, "skip_non_english": True}
        mocker.patch("batch_ocr.cli.merged_settings", return_value=settings)
        mock_process = mocker.patch("batch_ocr.cli.process_one_file", return_value=0)
        rc = main(["--config", cfg, str(input_dir)])
        assert rc == 0
        assert mock_process.call_count == 1

    def test_directory_mode_skips_markdown_files(self, tmp_path, mocker):
        cfg = str(tmp_path / "cfg.yaml")
        input_dir = tmp_path / "docs"
        input_dir.mkdir()
        (input_dir / "notes.md").touch()
        (input_dir / "scan.png").touch()
        mocker.patch("batch_ocr.cli.merged_settings", return_value=_SETTINGS_DEFAULTS)
        mock_process = mocker.patch("batch_ocr.cli.process_one_file", return_value=0)
        rc = main(["--config", cfg, str(input_dir)])
        assert rc == 0
        assert mock_process.call_count == 1

    def test_directory_mode_extension_filter(self, tmp_path, mocker):
        cfg = str(tmp_path / "cfg.yaml")
        input_dir = tmp_path / "docs"
        input_dir.mkdir()
        (input_dir / "a.pdf").touch()
        (input_dir / "b.png").touch()
        settings = {**_SETTINGS_DEFAULTS, "extensions": "pdf"}
        mocker.patch("batch_ocr.cli.merged_settings", return_value=settings)
        mock_process = mocker.patch("batch_ocr.cli.process_one_file", return_value=0)
        rc = main(["--config", cfg, str(input_dir)])
        assert rc == 0
        assert mock_process.call_count == 1

    def test_directory_mode_skips_unsupported(self, tmp_path, mocker):
        cfg = str(tmp_path / "cfg.yaml")
        input_dir = tmp_path / "docs"
        input_dir.mkdir()
        (input_dir / "scan.png").touch()
        (input_dir / "data.csv").touch()
        mocker.patch("batch_ocr.cli.merged_settings", return_value=_SETTINGS_DEFAULTS)
        mock_process = mocker.patch("batch_ocr.cli.process_one_file", return_value=0)
        rc = main(["--config", cfg, str(input_dir)])
        assert rc == 0
        assert mock_process.call_count == 1

    def test_directory_mode_skips_existing_markdown(self, tmp_path, mocker):
        cfg = str(tmp_path / "cfg.yaml")
        input_dir = tmp_path / "docs"
        input_dir.mkdir()
        (input_dir / "scan.png").touch()
        (input_dir / "scan-ocr.md").touch()
        mocker.patch("batch_ocr.cli.merged_settings", return_value=_SETTINGS_DEFAULTS)
        mock_process = mocker.patch("batch_ocr.cli.process_one_file", return_value=0)
        rc = main(["--config", cfg, str(input_dir)])
        assert rc == 0
        assert mock_process.call_count == 0

    def test_directory_dry_run(self, tmp_path, mocker, capsys):
        cfg = str(tmp_path / "cfg.yaml")
        input_dir = tmp_path / "docs"
        input_dir.mkdir()
        (input_dir / "a.png").touch()
        (input_dir / "b.pdf").touch()
        settings = {**_SETTINGS_DEFAULTS, "dry_run": True}
        mocker.patch("batch_ocr.cli.merged_settings", return_value=settings)
        mocker.patch("batch_ocr.cli.estimate_pdf_pages", return_value=5)
        rc = main(["--config", cfg, str(input_dir), "-d"])
        assert rc == 0
        captured = capsys.readouterr().out
        assert "[would-process]" in captured
        assert "Would process:" in captured

    def test_directory_mode_with_failures_returns_5(self, tmp_path, mocker):
        cfg = str(tmp_path / "cfg.yaml")
        input_dir = tmp_path / "docs"
        input_dir.mkdir()
        (input_dir / "a.png").touch()
        mocker.patch("batch_ocr.cli.merged_settings", return_value=_SETTINGS_DEFAULTS)
        mocker.patch("batch_ocr.cli.process_one_file", return_value=4)
        rc = main(["--config", cfg, str(input_dir)])
        assert rc == 5

    def test_directory_mode_pages_dir(self, tmp_path, mocker):
        cfg = str(tmp_path / "cfg.yaml")
        input_dir = tmp_path / "docs"
        input_dir.mkdir()
        (input_dir / "a.png").touch()
        pages_dir = tmp_path / "pages"
        settings = {**_SETTINGS_DEFAULTS, "pages_dir": str(pages_dir)}
        mocker.patch("batch_ocr.cli.merged_settings", return_value=settings)
        mock_process = mocker.patch("batch_ocr.cli.process_one_file", return_value=0)
        rc = main(["--config", cfg, str(input_dir)])
        assert rc == 0
        call_kwargs = mock_process.call_args[1]
        assert call_kwargs["pages_dir"] is not None

    def test_extension_filter_verbose_warning(self, tmp_path, mocker, capsys):
        cfg = str(tmp_path / "cfg.yaml")
        pdf_file = tmp_path / "doc.pdf"
        pdf_file.touch()
        settings = {**_SETTINGS_DEFAULTS, "verbose": True, "extensions": "pdf"}
        mocker.patch("batch_ocr.cli.merged_settings", return_value=settings)
        mocker.patch("batch_ocr.cli.process_one_file", return_value=0)
        rc = main(["--config", cfg, str(pdf_file)])
        assert rc == 0
        captured = capsys.readouterr().out
        assert "--extensions is directory-only" in captured

    def test_directory_mode_failed_verbose(self, tmp_path, mocker, capsys):
        cfg = str(tmp_path / "cfg.yaml")
        input_dir = tmp_path / "docs"
        input_dir.mkdir()
        (input_dir / "a.png").touch()
        settings = {**_SETTINGS_DEFAULTS, "verbose": True}
        mocker.patch("batch_ocr.cli.merged_settings", return_value=settings)
        mocker.patch("batch_ocr.cli.process_one_file", return_value=4)
        rc = main(["--config", cfg, str(input_dir)])
        assert rc == 5
        captured = capsys.readouterr().out
        assert "[skip] failed processing" in captured

    def test_dry_run_single_file_non_pdf(self, tmp_path, mocker, capsys):
        cfg = str(tmp_path / "cfg.yaml")
        png_file = tmp_path / "doc.png"
        png_file.touch()
        settings = {**_SETTINGS_DEFAULTS, "dry_run": True}
        mocker.patch("batch_ocr.cli.merged_settings", return_value=settings)
        rc = main(["--config", cfg, str(png_file), "-d"])
        assert rc == 0
        captured = capsys.readouterr().out
        assert "[would-process]" in captured
        assert "Would process:" in captured
        assert "Total files: 1" in captured


# -- remaining coverage gaps --------------------------------------------------


class TestProcessOneFileNoPages:
    def test_no_pages_returns_3(self, mocker, tmp_path):
        input_file = tmp_path / "input.pdf"
        input_file.touch()
        output_file = tmp_path / "output.md"
        mocker.patch("batch_ocr.cli.extract_pages_to_png", return_value=[])
        rc = process_one_file(
            input_path=input_file,
            output_path=output_file,
            model="test",
            prompt="p",
            endpoint="http://localhost:11434",
            api_path="/api/chat",
            api_token=None,
            token_header="Authorization",
            system_prompt=None,
            timeout=30,
            verbose=False,
            continue_on_error=False,
            pages_dir=None,
        )
        assert rc == 3

    def test_no_pages_verbose(self, mocker, tmp_path, capsys):
        input_file = tmp_path / "input.pdf"
        input_file.touch()
        output_file = tmp_path / "output.md"
        mocker.patch("batch_ocr.cli.extract_pages_to_png", return_value=[])
        rc = process_one_file(
            input_path=input_file,
            output_path=output_file,
            model="test",
            prompt="p",
            endpoint="http://localhost:11434",
            api_path="/api/chat",
            api_token=None,
            token_header="Authorization",
            system_prompt=None,
            timeout=30,
            verbose=True,
            continue_on_error=False,
            pages_dir=None,
        )
        assert rc == 3


class TestMainExtendedCoverage:
    def test_invalid_extension_filter_returns_2(self, tmp_path, mocker):
        cfg = str(tmp_path / "cfg.yaml")
        pdf_file = tmp_path / "doc.pdf"
        pdf_file.touch()
        settings = {**_SETTINGS_DEFAULTS, "extensions": "docx"}
        mocker.patch("batch_ocr.cli.merged_settings", return_value=settings)
        rc = main(["--config", cfg, str(pdf_file)])
        assert rc == 2

    def test_dry_run_single_pdf_estimate_failure(self, tmp_path, mocker, capsys):
        cfg = str(tmp_path / "cfg.yaml")
        pdf_file = tmp_path / "doc.pdf"
        pdf_file.touch()
        settings = {**_SETTINGS_DEFAULTS, "dry_run": True}
        mocker.patch("batch_ocr.cli.merged_settings", return_value=settings)
        mocker.patch(
            "batch_ocr.cli.estimate_pdf_pages",
            side_effect=RuntimeError("corrupt"),
        )
        rc = main(["--config", cfg, str(pdf_file), "-d"])
        assert rc == 0
        captured = capsys.readouterr().out
        assert "[warn]" in captured

    def test_directory_dry_run_skips_md_file(self, tmp_path, mocker, capsys):
        cfg = str(tmp_path / "cfg.yaml")
        input_dir = tmp_path / "docs"
        input_dir.mkdir()
        (input_dir / "notes.md").touch()
        settings = {**_SETTINGS_DEFAULTS, "dry_run": True}
        mocker.patch("batch_ocr.cli.merged_settings", return_value=settings)
        rc = main(["--config", cfg, str(input_dir), "-d"])
        assert rc == 0
        captured = capsys.readouterr().out
        assert "[skip] markdown source file:" in captured

    def test_directory_verbose_unsupported_ext(self, tmp_path, mocker, capsys):
        cfg = str(tmp_path / "cfg.yaml")
        input_dir = tmp_path / "docs"
        input_dir.mkdir()
        (input_dir / "data.csv").touch()
        settings = {**_SETTINGS_DEFAULTS, "verbose": True}
        mocker.patch("batch_ocr.cli.merged_settings", return_value=settings)
        rc = main(["--config", cfg, str(input_dir)])
        assert rc == 0
        captured = capsys.readouterr().out
        assert "[skip] unsupported extension:" in captured

    def test_directory_dry_run_skips_existing_md(self, tmp_path, mocker, capsys):
        cfg = str(tmp_path / "cfg.yaml")
        input_dir = tmp_path / "docs"
        input_dir.mkdir()
        (input_dir / "scan.png").touch()
        (input_dir / "scan-ocr.md").touch()
        settings = {**_SETTINGS_DEFAULTS, "dry_run": True}
        mocker.patch("batch_ocr.cli.merged_settings", return_value=settings)
        rc = main(["--config", cfg, str(input_dir), "-d"])
        assert rc == 0
        captured = capsys.readouterr().out
        assert "[skip] markdown exists:" in captured

    def test_directory_dry_run_pdf_estimate_failure(self, tmp_path, mocker, capsys):
        cfg = str(tmp_path / "cfg.yaml")
        input_dir = tmp_path / "docs"
        input_dir.mkdir()
        (input_dir / "a.pdf").touch()
        settings = {**_SETTINGS_DEFAULTS, "dry_run": True}
        mocker.patch("batch_ocr.cli.merged_settings", return_value=settings)
        mocker.patch(
            "batch_ocr.cli.estimate_pdf_pages",
            side_effect=RuntimeError("corrupt"),
        )
        rc = main(["--config", cfg, str(input_dir), "-d"])
        assert rc == 0
        captured = capsys.readouterr().out
        assert "[warn]" in captured


# -- _handle_sigint ----------------------------------------------------------


class TestHandleSigint:
    def test_raises_system_exit_130(self):
        with pytest.raises(SystemExit) as exc_info:
            _handle_sigint(2, None)
        assert exc_info.value.code == 130


# -- existing output -----------------------------------------------------------


class TestExistingOutput:
    @pytest.fixture()
    def scan(self, tmp_path, tmp_png, mocker):
        """A one page scan whose OCR result is "new text"."""
        src = tmp_path / "scan.pdf"
        src.touch()
        mocker.patch("batch_ocr.cli.merged_settings", return_value=_SETTINGS_DEFAULTS)
        mocker.patch(
            "batch_ocr.cli.extract_pages_to_png",
            return_value=[PageImage(1, "page 1", tmp_png)],
        )
        mocker.patch(
            "batch_ocr.cli.ocr_one_page",
            return_value=OcrResult(content="new text", input_tokens=1, output_tokens=1),
        )
        return src

    @pytest.mark.parametrize("name", ["scan-ocr.md", "scan.md", "scan-ocr-en.md"])
    def test_single_file_keeps_existing(self, scan, name, capsys):
        existing = scan.with_name(name)
        existing.write_text("corrected by hand")
        rc = main([str(scan)])
        assert rc == 0
        assert existing.read_text() == "corrected by hand"
        assert f"[skip] markdown exists: {existing}" in capsys.readouterr().out

    def test_single_file_dry_run_reports_existing(self, scan, mocker, capsys):
        scan.with_name("scan-ocr.md").touch()
        settings = {**_SETTINGS_DEFAULTS, "dry_run": True}
        mocker.patch("batch_ocr.cli.merged_settings", return_value=settings)
        assert main([str(scan), "-d"]) == 0
        out = capsys.readouterr().out
        assert "[skip] markdown exists" in out
        assert "[would-process]" not in out

    # Worked before too, must not be caught by the skip
    def test_output_flag_replaces_existing(self, scan):
        existing = scan.with_name("scan-ocr.md")
        existing.write_text("old text")
        assert main([str(scan), "-o", str(existing)]) == 0
        assert "new text" in existing.read_text()


# -- failed pages --------------------------------------------------------------


class TestFailedPages:
    @pytest.fixture()
    def incomplete(self, tmp_path, tmp_png, mocker):
        """A folder with a three page scan, of which page 2 has just failed."""
        docs = tmp_path / "docs"
        docs.mkdir()
        (docs / "scan.pdf").touch()
        settings = {**_SETTINGS_DEFAULTS, "continue_on_error": True}
        mocker.patch("batch_ocr.cli.merged_settings", return_value=settings)
        mocker.patch(
            "batch_ocr.cli.extract_pages_to_png",
            return_value=[PageImage(i, f"page {i}", tmp_png) for i in (1, 2, 3)],
        )
        page = OcrResult(content="text", input_tokens=1, output_tokens=1)
        ocr = mocker.patch("batch_ocr.cli.ocr_one_page")
        ocr.side_effect = [page, RuntimeError("timed out"), page]
        assert main([str(docs)]) == 5
        ocr.side_effect = None
        ocr.return_value = page
        ocr.reset_mock()
        return docs / "scan-ocr.md"

    def test_good_pages_are_written(self, incomplete):
        content = incomplete.read_text()
        assert content.count("text") == 2
        assert "**OCR error on page 2:**" in content

    @pytest.mark.parametrize("target, code", [("", 5), ("scan.pdf", 4)])
    def test_next_run_still_fails_and_keeps_file(self, incomplete, target, code, capsys):
        edited = "corrected by hand\n" + incomplete.read_text()
        incomplete.write_text(edited)
        assert main([str(incomplete.parent / target)]) == code
        assert incomplete.read_text() == edited
        assert "has failed pages" in capsys.readouterr().out

    def test_retried_once_deleted(self, incomplete):
        incomplete.unlink()
        assert main([str(incomplete.parent)]) == 0
        assert incomplete.read_text().count("text") == 3

    def test_output_flag_replaces_incomplete(self, incomplete):
        scan = incomplete.with_name("scan.pdf")
        assert main([str(scan), "-o", str(incomplete)]) == 0
        assert "OCR error" not in incomplete.read_text()

    # Worked before too, must not be counted as failed
    def test_other_existing_files_are_plain_skips(self, tmp_path, mocker):
        mocker.patch("batch_ocr.cli.merged_settings", return_value=_SETTINGS_DEFAULTS)
        for name in ("a.png", "b.png", "c.png"):
            (tmp_path / name).touch()
        (tmp_path / "a-ocr.md").write_text("mentions **OCR error on page 2:** in passing")
        (tmp_path / "b-ocr.md").write_bytes(b"caf\xe9")
        (tmp_path / "c-ocr.md").mkdir()
        assert main([str(tmp_path)]) == 0

    def test_dry_run_with_incomplete_returns_0(self, incomplete, mocker):
        settings = {**_SETTINGS_DEFAULTS, "dry_run": True}
        mocker.patch("batch_ocr.cli.merged_settings", return_value=settings)
        assert main([str(incomplete.with_name("scan.pdf")), "-d"]) == 0
