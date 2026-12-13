# Which image files the engine can read, and which ones their header already proves opaque, so
# the pixels of a JPEG or an RGB PNG are never decoded just to look for transparency.
import struct
from pathlib import Path

SUPPORTED_EXTENSIONS = frozenset(
    {".bmp", ".jpeg", ".jpg", ".png", ".tga", ".tif", ".tiff", ".webp"}
)

FILE_FILTER = ";".join(f"*{extension}" for extension in sorted(SUPPORTED_EXTENSIONS))

JPEG_SIGNATURE = b"\xff\xd8\xff"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
# Gray, RGB and palette PNGs carry no alpha channel; only a tRNS chunk can make them transparent.
_PNG_OPAQUE_COLOR_TYPES = frozenset({0, 2, 3})
_PNG_COLOR_TYPE_OFFSET = len(PNG_SIGNATURE) + 17
_PNG_CHUNK_OVERHEAD = 12


def is_supported(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


def cannot_be_transparent(head: bytes) -> bool:
    if head.startswith(JPEG_SIGNATURE):
        return True
    if not head.startswith(PNG_SIGNATURE) or len(head) <= _PNG_COLOR_TYPE_OFFSET:
        return False
    if head[_PNG_COLOR_TYPE_OFFSET] not in _PNG_OPAQUE_COLOR_TYPES:
        return False
    return _image_data_comes_before_transparency(head)


def _image_data_comes_before_transparency(head: bytes) -> bool:
    offset = len(PNG_SIGNATURE)
    while offset + 8 <= len(head):
        size, kind = struct.unpack_from("!I4s", head, offset)
        if kind in {b"tRNS", b"IDAT"}:
            return kind == b"IDAT"
        offset += size + _PNG_CHUNK_OVERHEAD
    return False
