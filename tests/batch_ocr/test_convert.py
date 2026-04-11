from __future__ import annotations

from pathlib import Path

import pytest

from PIL import UnidentifiedImageError

from batch_ocr.convert import (
    _convert_svg_to_png,
    _convert_with_imagemagick,
    _list_extracted_pngs,
    _to_png_path,
    extract_pages_to_png,
    image_to_png_pages,
    pdf_to_png_pages,
)
from batch_ocr.models import PageImage


class TestToPngPath:
    def test_formats_index_with_zero_padding(self):
        result = _to_png_path(Path("/tmp/out"), 1)
        assert result == Path("/tmp/out/page_0001.png")

    def test_formats_large_index(self):
        result = _to_png_path(Path("/tmp/out"), 9999)
        assert result == Path("/tmp/out/page_9999.png")

    def test_preserves_directory(self):
        result = _to_png_path(Path("/some/nested/dir"), 42)
        assert result == Path("/some/nested/dir/page_0042.png")


class TestPdfToPngPages:
    def test_converts_two_page_pdf(self, mocker, tmp_path):
        mock_pil_img = mocker.MagicMock()

        mock_render = mocker.MagicMock()
        mock_render.to_pil.return_value = mock_pil_img

        mock_page_0 = mocker.MagicMock()
        mock_page_0.render.return_value = mock_render

        mock_page_1 = mocker.MagicMock()
        mock_page_1.render.return_value = mock_render

        mock_doc = mocker.MagicMock()
        mock_doc.__len__ = mocker.MagicMock(return_value=2)
        mock_doc.__getitem__ = mocker.MagicMock(side_effect=[mock_page_0, mock_page_1])

        mocker.patch("batch_ocr.convert.pdfium.PdfDocument", return_value=mock_doc)

        result = pdf_to_png_pages(Path("/fake/doc.pdf"), tmp_path)

        assert len(result) == 2
        assert all(isinstance(p, PageImage) for p in result)
        assert result[0].index == 1
        assert result[0].source_label == "page 1"
        assert result[0].png_path == tmp_path / "page_0001.png"
        assert result[1].index == 2
        assert result[1].source_label == "page 2"
        assert result[1].png_path == tmp_path / "page_0002.png"

        assert mock_pil_img.save.call_count == 2
        mock_page_0.render.assert_called_once_with(scale=1)
        mock_page_1.render.assert_called_once_with(scale=1)
        mock_page_0.close.assert_called_once()
        mock_page_1.close.assert_called_once()
        mock_doc.close.assert_called_once()


class TestImageToPngPages:
    def test_single_frame_png_copies_file(self, mocker, tmp_path):
        mock_img = mocker.MagicMock()
        mock_img.n_frames = 1
        mock_img.__enter__ = mocker.MagicMock(return_value=mock_img)
        mock_img.__exit__ = mocker.MagicMock(return_value=False)
        mocker.patch("batch_ocr.convert.Image.open", return_value=mock_img)

        mock_copy2 = mocker.patch("batch_ocr.convert.shutil.copy2")

        source = Path("/fake/image.png")
        result = image_to_png_pages(source, tmp_path)

        assert len(result) == 1
        assert result[0].index == 1
        assert result[0].source_label == "image 1"
        assert result[0].png_path == tmp_path / "page_0001.png"
        mock_copy2.assert_called_once_with(source, tmp_path / "page_0001.png")

    def test_single_frame_non_png_converts(self, mocker, tmp_path):
        mock_img = mocker.MagicMock()
        mock_img.n_frames = 1
        mock_img.__enter__ = mocker.MagicMock(return_value=mock_img)
        mock_img.__exit__ = mocker.MagicMock(return_value=False)
        mock_converted = mocker.MagicMock()
        mock_img.convert.return_value = mock_converted
        mocker.patch("batch_ocr.convert.Image.open", return_value=mock_img)

        source = Path("/fake/image.jpg")
        result = image_to_png_pages(source, tmp_path)

        assert len(result) == 1
        assert result[0].index == 1
        mock_img.convert.assert_called_once_with("RGBA")
        mock_converted.save.assert_called_once_with(
            tmp_path / "page_0001.png", format="PNG"
        )

    def test_multi_frame_image(self, mocker, tmp_path):
        mock_img = mocker.MagicMock()
        mock_img.n_frames = 3
        mock_img.__enter__ = mocker.MagicMock(return_value=mock_img)
        mock_img.__exit__ = mocker.MagicMock(return_value=False)
        mocker.patch("batch_ocr.convert.Image.open", return_value=mock_img)

        frames = []
        for _ in range(3):
            frame = mocker.MagicMock()
            mock_converted = mocker.MagicMock()
            frame.convert.return_value = mock_converted
            frames.append(frame)

        mocker.patch(
            "batch_ocr.convert.ImageSequence.Iterator", return_value=iter(frames)
        )

        result = image_to_png_pages(Path("/fake/anim.gif"), tmp_path)

        assert len(result) == 3
        for i, page in enumerate(result, start=1):
            assert page.index == i
            assert page.source_label == f"frame {i}"
            assert page.png_path == tmp_path / f"page_{i:04d}.png"

        for frame in frames:
            frame.convert.assert_called_once_with("RGBA")
            frame.convert.return_value.save.assert_called_once()


class TestConvertSvgToPng:
    def test_calls_svg2png_with_correct_args(self, mocker, tmp_path):
        mock_svg2png = mocker.MagicMock()
        mock_cairosvg = mocker.MagicMock()
        mock_cairosvg.svg2png = mock_svg2png
        mocker.patch.dict("sys.modules", {"cairosvg": mock_cairosvg})

        source = Path("/fake/drawing.svg")
        result = _convert_svg_to_png(source, tmp_path)

        assert len(result) == 1
        assert result[0].index == 1
        assert result[0].source_label == "image 1"
        assert result[0].png_path == tmp_path / "page_0001.png"
        mock_svg2png.assert_called_once_with(
            url=str(source), write_to=str(tmp_path / "page_0001.png")
        )


class TestConvertWithImagemagick:
    def test_calls_subprocess_with_magick(self, mocker, tmp_path):
        mocker.patch("batch_ocr.convert.shutil.which", return_value="/usr/bin/magick")
        mock_run = mocker.patch("batch_ocr.convert.subprocess.run")
        mocker.patch(
            "batch_ocr.convert._list_extracted_pngs",
            return_value=[Path(tmp_path / "page_0000.png")],
        )

        source = Path("/fake/image.webp")
        result = _convert_with_imagemagick(source, tmp_path)

        mock_run.assert_called_once_with(
            ["/usr/bin/magick", str(source), "-coalesce", str(tmp_path / "page_%04d.png")],
            check=True,
            stdout=mocker.ANY,
            stderr=mocker.ANY,
            text=True,
        )
        assert len(result) == 1
        assert result[0].index == 1
        assert result[0].png_path == tmp_path / "page_0000.png"

    def test_no_converter_raises_runtime_error(self, mocker, tmp_path):
        mocker.patch("batch_ocr.convert.shutil.which", return_value=None)

        with pytest.raises(RuntimeError, match="Vector conversion dependency missing"):
            _convert_with_imagemagick(Path("/fake/drawing.svg"), tmp_path)


class TestExtractPagesToPng:
    def test_pdf_dispatches_to_pdf_to_png_pages(self, mocker, tmp_path):
        mock_pdf = mocker.patch(
            "batch_ocr.convert.pdf_to_png_pages",
            return_value=[PageImage(index=1, source_label="page 1", png_path=tmp_path / "p.png")],
        )

        result = extract_pages_to_png(Path("/fake/doc.pdf"), tmp_path)

        mock_pdf.assert_called_once_with(Path("/fake/doc.pdf"), tmp_path)
        assert len(result) == 1

    def test_svg_tries_cairosvg_first(self, mocker, tmp_path):
        expected = [PageImage(index=1, source_label="image 1", png_path=tmp_path / "p.png")]
        mock_svg = mocker.patch(
            "batch_ocr.convert._convert_svg_to_png", return_value=expected
        )
        mock_im = mocker.patch("batch_ocr.convert._convert_with_imagemagick")

        result = extract_pages_to_png(Path("/fake/drawing.svg"), tmp_path)

        mock_svg.assert_called_once_with(Path("/fake/drawing.svg"), tmp_path)
        mock_im.assert_not_called()
        assert result == expected

    def test_svg_falls_back_to_imagemagick(self, mocker, tmp_path):
        mocker.patch(
            "batch_ocr.convert._convert_svg_to_png",
            side_effect=RuntimeError("cairosvg unavailable"),
        )
        expected = [PageImage(index=1, source_label="frame 1", png_path=tmp_path / "p.png")]
        mock_im = mocker.patch(
            "batch_ocr.convert._convert_with_imagemagick", return_value=expected
        )

        result = extract_pages_to_png(Path("/fake/drawing.svg"), tmp_path)

        mock_im.assert_called_once_with(Path("/fake/drawing.svg"), tmp_path)
        assert result == expected

    def test_jpg_dispatches_to_image_to_png_pages(self, mocker, tmp_path):
        expected = [PageImage(index=1, source_label="image 1", png_path=tmp_path / "p.png")]
        mock_img = mocker.patch(
            "batch_ocr.convert.image_to_png_pages", return_value=expected
        )

        result = extract_pages_to_png(Path("/fake/photo.jpg"), tmp_path)

        mock_img.assert_called_once_with(Path("/fake/photo.jpg"), tmp_path)
        assert result == expected


class TestListExtractedPngs:
    def test_returns_sorted_page_pngs(self, tmp_path):
        (tmp_path / "page_0002.png").touch()
        (tmp_path / "page_0001.png").touch()
        (tmp_path / "other.txt").touch()
        result = _list_extracted_pngs(tmp_path)
        assert [p.name for p in result] == ["page_0001.png", "page_0002.png"]


class TestConvertSvgToPngImportFailure:
    def test_raises_when_cairosvg_unavailable(self, mocker, tmp_path):
        mocker.patch.dict("sys.modules", {"cairosvg": None})
        with pytest.raises(RuntimeError, match="cairosvg unavailable"):
            _convert_svg_to_png(Path("/fake/drawing.svg"), tmp_path)


class TestConvertWithImagemagickConvertBinary:
    def test_uses_convert_when_magick_not_found(self, mocker, tmp_path):
        mocker.patch(
            "batch_ocr.convert.shutil.which",
            side_effect=lambda cmd: "/usr/bin/convert" if cmd == "convert" else None,
        )
        mock_run = mocker.patch("batch_ocr.convert.subprocess.run")
        mocker.patch(
            "batch_ocr.convert._list_extracted_pngs",
            return_value=[Path(tmp_path / "page_0000.png")],
        )

        result = _convert_with_imagemagick(Path("/fake/image.webp"), tmp_path)
        cmd = mock_run.call_args[0][0]
        assert cmd[0] == "/usr/bin/convert"

    def test_no_pngs_produced_raises(self, mocker, tmp_path):
        mocker.patch("batch_ocr.convert.shutil.which", return_value="/usr/bin/magick")
        mocker.patch("batch_ocr.convert.subprocess.run")
        mocker.patch("batch_ocr.convert._list_extracted_pngs", return_value=[])

        with pytest.raises(RuntimeError, match="no PNG pages"):
            _convert_with_imagemagick(Path("/fake/image.webp"), tmp_path)

    def test_non_digit_stem_uses_enumerate_index(self, mocker, tmp_path):
        mocker.patch("batch_ocr.convert.shutil.which", return_value="/usr/bin/magick")
        mocker.patch("batch_ocr.convert.subprocess.run")
        mocker.patch(
            "batch_ocr.convert._list_extracted_pngs",
            return_value=[Path(tmp_path / "page_abc.png")],
        )

        result = _convert_with_imagemagick(Path("/fake/image.webp"), tmp_path)
        assert result[0].index == 1

    def test_cleans_stale_pngs(self, mocker, tmp_path):
        stale = tmp_path / "page_0001.png"
        stale.touch()

        mocker.patch("batch_ocr.convert.shutil.which", return_value="/usr/bin/magick")
        mocker.patch("batch_ocr.convert.subprocess.run")
        mocker.patch(
            "batch_ocr.convert._list_extracted_pngs",
            return_value=[Path(tmp_path / "page_0000.png")],
        )

        _convert_with_imagemagick(Path("/fake/image.webp"), tmp_path)
        assert not stale.exists()


class TestExtractPagesToPngFallback:
    def test_non_svg_falls_back_to_imagemagick_on_pillow_error(self, mocker, tmp_path):
        mocker.patch(
            "batch_ocr.convert.image_to_png_pages",
            side_effect=UnidentifiedImageError("bad"),
        )
        expected = [
            PageImage(index=1, source_label="frame 1", png_path=tmp_path / "p.png")
        ]
        mock_im = mocker.patch(
            "batch_ocr.convert._convert_with_imagemagick", return_value=expected
        )
        mocker.patch("batch_ocr.convert.shutil.which", return_value="/usr/bin/magick")

        result = extract_pages_to_png(Path("/fake/image.heic"), tmp_path)
        mock_im.assert_called_once()
        assert result == expected

    def test_vector_without_converter_raises(self, mocker, tmp_path):
        mocker.patch(
            "batch_ocr.convert.image_to_png_pages", side_effect=OSError("bad")
        )
        mocker.patch("batch_ocr.convert.shutil.which", return_value=None)

        with pytest.raises(RuntimeError, match="Vector conversion dependency"):
            extract_pages_to_png(Path("/fake/drawing.eps"), tmp_path)
