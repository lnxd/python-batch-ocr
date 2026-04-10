from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image, ImageSequence, UnidentifiedImageError

from .constants import VECTOR_EXTENSIONS, vector_dependency_help
from .models import PageImage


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
