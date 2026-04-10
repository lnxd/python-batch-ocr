from __future__ import annotations

PROMPTS = {
    "text": "Text Recognition:",
    "table": "Table Recognition:",
    "figure": "Figure Recognition:",
}

SUPPORTED_EXTENSIONS = {
    # documents / vector
    ".pdf",
    ".svg",
    ".svgz",
    ".eps",
    ".ps",
    ".ai",
    ".wmf",
    ".emf",
    # raster
    ".png",
    ".apng",
    ".jpg",
    ".jpeg",
    ".jpe",
    ".jfif",
    ".gif",
    ".bmp",
    ".dib",
    ".tif",
    ".tiff",
    ".webp",
    ".avif",
    ".heic",
    ".heif",
    ".jp2",
    ".j2k",
    ".jpf",
    ".jpx",
    ".jpm",
    ".mj2",
    ".ppm",
    ".pgm",
    ".pbm",
    ".pnm",
    ".tga",
    ".dds",
    ".ico",
    ".icns",
    ".hdr",
    ".exr",
}

VECTOR_EXTENSIONS = {".svg", ".svgz", ".eps", ".ps", ".ai", ".wmf", ".emf"}


def vector_dependency_help(include_cairosvg: bool) -> str:
    lines = [
        "Vector conversion dependency missing.",
        "Install ImageMagick (recommended fallback converter):",
        "- macOS (Homebrew): brew install imagemagick",
        "- Linux (Debian/Ubuntu): sudo apt-get update && sudo apt-get install -y imagemagick",
    ]
    if include_cairosvg:
        lines.extend(
            [
                "Optional SVG-native path (for .svg/.svgz):",
                "- Install cairo libs then cairosvg:",
                "  - macOS: brew install cairo && uv pip install cairosvg",
                "  - Linux (Debian/Ubuntu): sudo apt-get install -y libcairo2 && uv pip install cairosvg",
            ]
        )
    return "\n".join(lines)
