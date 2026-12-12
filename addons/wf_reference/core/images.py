from pathlib import Path

SUPPORTED_EXTENSIONS = frozenset(
    {".bmp", ".exr", ".jpeg", ".jpg", ".png", ".tga", ".tif", ".tiff", ".webp"}
)

FILE_FILTER = ";".join(f"*{extension}" for extension in sorted(SUPPORTED_EXTENSIONS))


def is_supported(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


def reference_name(path: Path) -> str:
    return f"REF_{path.stem}"
