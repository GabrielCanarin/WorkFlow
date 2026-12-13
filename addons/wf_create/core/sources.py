# Which image files the engine can read.
from pathlib import Path

SUPPORTED_EXTENSIONS = frozenset(
    {".bmp", ".jpeg", ".jpg", ".png", ".tga", ".tif", ".tiff", ".webp"}
)

FILE_FILTER = ";".join(f"*{extension}" for extension in sorted(SUPPORTED_EXTENSIONS))


def is_supported(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_EXTENSIONS
