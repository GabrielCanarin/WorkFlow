import struct
from pathlib import Path

import pytest

from wf_create.core.sources import (
    FILE_FILTER,
    PNG_SIGNATURE,
    cannot_be_transparent,
    is_supported,
)


@pytest.mark.parametrize("name", ["shark.png", "car.JPG", "lantern.webp", "witch.tiff"])
def test_is_supported_accepts_images_the_engine_reads(name):
    assert is_supported(Path(name))


@pytest.mark.parametrize("name", ["notes.txt", "scan.exr", "model.glb", "png"])
def test_is_supported_rejects_other_files(name):
    assert not is_supported(Path(name))


def test_file_filter_lists_every_supported_extension():
    assert "*.png" in FILE_FILTER.split(";")
    assert all(pattern.startswith("*.") for pattern in FILE_FILTER.split(";"))


def png_head(color_type: int, *chunks: bytes) -> bytes:
    header = struct.pack("!IIBBBBB", 8, 8, 8, color_type, 0, 0, 0)
    return PNG_SIGNATURE + chunk(b"IHDR", header) + b"".join(chunks) + chunk(b"IDAT", b"x")


def chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack("!I", len(data)) + kind + data + b"\0\0\0\0"


@pytest.mark.parametrize(
    "head",
    [
        b"\xff\xd8\xff\xe0" + b"\0" * 16,
        png_head(2),
        png_head(0, chunk(b"gAMA", b"\0\0\0\1")),
        png_head(3, chunk(b"PLTE", b"\0" * 3)),
    ],
)
def test_cannot_be_transparent_for_files_without_alpha(head):
    assert cannot_be_transparent(head)


@pytest.mark.parametrize(
    "head",
    [
        png_head(6),
        png_head(4),
        png_head(3, chunk(b"PLTE", b"\0" * 3), chunk(b"tRNS", b"\0")),
        png_head(2, chunk(b"tRNS", b"\0" * 6)),
        png_head(2)[:40],
        b"RIFF\0\0\0\0WEBPVP8X",
        b"",
    ],
)
def test_cannot_be_transparent_leaves_the_rest_to_the_pixels(head):
    assert not cannot_be_transparent(head)
