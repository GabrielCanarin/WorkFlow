# Small RGB PNG files without Blender, for the parts run: a white picture with one coloured box,
# which is how a drawn part on white looks.
import struct
import zlib

WHITE = (255, 255, 255)
DARK = (40, 40, 40)


def png_bytes(
    width: int,
    height: int,
    box: tuple[int, int, int, int] | None = None,
    color: tuple[int, int, int] = DARK,
) -> bytes:
    left, top, right, bottom = box or (0, 0, 0, 0)
    rows = bytearray()
    for y in range(height):
        row = bytearray()
        for x in range(width):
            row += bytes(color if left <= x < right and top <= y < bottom else WHITE)
        rows += b"\x00" + bytes(row)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(bytes(rows)))
        + _chunk(b"IEND", b"")
    )


def _chunk(kind: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(kind + data)
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)


def centered(size: int = 16) -> tuple[int, int, int, int]:
    return (size // 4, size // 4, 3 * size // 4, 3 * size // 4)
