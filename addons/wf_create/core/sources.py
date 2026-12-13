# Where the Image card takes its picture from, and which files the engine can read.
from enum import StrEnum
from pathlib import Path


class ImageSource(StrEnum):
    REFERENCE = "REFERENCE"
    FILE = "FILE"


SUPPORTED_EXTENSIONS = frozenset(
    {".bmp", ".jpeg", ".jpg", ".png", ".tga", ".tif", ".tiff", ".webp"}
)

FILE_FILTER = ";".join(f"*{extension}" for extension in sorted(SUPPORTED_EXTENSIONS))


def is_supported(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_EXTENSIONS
