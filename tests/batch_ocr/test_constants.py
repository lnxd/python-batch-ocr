from __future__ import annotations

from batch_ocr.constants import (
    DEFAULT_SUPPORTED_EXTENSIONS,
    PROMPTS,
    VECTOR_EXTENSIONS,
    vector_dependency_help,
)


class TestPrompts:
    def test_has_expected_keys(self):
        assert set(PROMPTS.keys()) == {"text", "table", "figure"}

    def test_values_are_non_empty_strings(self):
        for key, value in PROMPTS.items():
            assert isinstance(value, str)
            assert len(value) > 0


class TestDefaultSupportedExtensions:
    def test_contains_common_image_formats(self):
        for ext in (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tiff", ".webp"):
            assert ext in DEFAULT_SUPPORTED_EXTENSIONS

    def test_contains_pdf(self):
        assert ".pdf" in DEFAULT_SUPPORTED_EXTENSIONS

    def test_contains_svg(self):
        assert ".svg" in DEFAULT_SUPPORTED_EXTENSIONS

    def test_all_extensions_start_with_dot(self):
        for ext in DEFAULT_SUPPORTED_EXTENSIONS:
            assert ext.startswith(".")


class TestVectorExtensions:
    def test_contains_svg_formats(self):
        assert ".svg" in VECTOR_EXTENSIONS
        assert ".svgz" in VECTOR_EXTENSIONS

    def test_svg_overlap_with_supported(self):
        overlap = VECTOR_EXTENSIONS & DEFAULT_SUPPORTED_EXTENSIONS
        assert ".svg" in overlap
        assert ".svgz" in overlap

    def test_all_extensions_start_with_dot(self):
        for ext in VECTOR_EXTENSIONS:
            assert ext.startswith(".")


class TestVectorDependencyHelp:
    def test_without_cairosvg(self):
        result = vector_dependency_help(False)
        assert "ImageMagick" in result
        assert "cairosvg" not in result

    def test_with_cairosvg(self):
        result = vector_dependency_help(True)
        assert "ImageMagick" in result
        assert "cairosvg" in result

    def test_returns_string(self):
        assert isinstance(vector_dependency_help(False), str)
        assert isinstance(vector_dependency_help(True), str)
