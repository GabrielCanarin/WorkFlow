# Writes small RGB PNG files without Blender, for the parts checks: a white picture with one
# coloured box, which is how a drawn part on white looks to the checks.
import struct
import zlib
from pathlib import Path

WHITE = (255, 255, 255)
DARK = (40, 40, 40)
SKIN = (224, 172, 140)


def png_bytes(
    width: int,
    height: int,
    box: tuple[int, int, int, int] | None = None,
    color: tuple[int, int, int] = DARK,
    filter_type: int = 0,
) -> bytes:
    left, top, right, bottom = box or (0, 0, 0, 0)
    rows = bytearray()
    for y in range(height):
        row = bytearray()
        for x in range(width):
            row += bytes(color if left <= x < right and top <= y < bottom else WHITE)
        rows += bytes([filter_type]) + _filtered(row, filter_type)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(bytes(rows)))
        + _chunk(b"IEND", b"")
    )


def _filtered(row: bytearray, filter_type: int) -> bytes:
    if filter_type == 0:
        return bytes(row)
    if filter_type == 1:
        return bytes((row[i] - (row[i - 3] if i >= 3 else 0)) & 0xFF for i in range(len(row)))
    raise ValueError(f"Only filters 0 and 1 are written, got {filter_type}.")


def _chunk(kind: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(kind + data)
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)


def write_png(path: Path, *args, **kwargs) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_bytes(*args, **kwargs))
    return path


def centered(size: int = 16) -> tuple[int, int, int, int]:
    return (size // 4, size // 4, 3 * size // 4, 3 * size // 4)
