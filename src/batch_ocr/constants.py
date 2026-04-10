from __future__ import annotations

PROMPTS = {
    "text": "Text Recognition:",
    "table": "Table Recognition:",
    "figure": "Figure Recognition:",
}

DEFAULT_SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
    ".svg",
    ".svgz",
    ".heic",
    ".heif",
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
