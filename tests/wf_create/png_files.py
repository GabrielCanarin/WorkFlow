# Small RGB PNG files without Blender, for the parts run: a white picture with one coloured box,
# which is how a drawn part on white looks, or a white box on black, which is how a mask looks.
import struct
import zlib

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
DARK = (40, 40, 40)
_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_RGB = 2


Box = tuple[int, int, int, int]


def png_bytes(  # noqa: PLR0913, PLR0917 - a picture: its size, box, colors and the hole in the box
    width: int,
    height: int,
    box: Box | None = None,
    color: tuple[int, int, int] = DARK,
    background: tuple[int, int, int] = WHITE,
    hole: Box | None = None,
) -> bytes:
    rows = bytearray()
    for y in range(height):
        row = bytearray()
        for x in range(width):
            inside = _holds(box, x, y) and not _holds(hole, x, y)
            row += bytes(color if inside else background)
        rows += b"\x00" + bytes(row)
    return packed(width, height, bytes(rows))


def _holds(box: Box | None, x: int, y: int) -> bool:
    return box is not None and box[0] <= x < box[2] and box[1] <= y < box[3]


def mask_bytes(width: int, height: int, box: Box | None = None, hole: Box | None = None) -> bytes:
    return png_bytes(width, height, box, WHITE, BLACK, hole)


def packed(  # noqa: PLR0913, PLR0917 - the fields of a PNG header
    width: int,
    height: int,
    rows: bytes,
    color_type: int = _RGB,
    depth: int = 8,
    interlace: int = 0,
) -> bytes:
    # A PNG around scanlines that already carry their filter bytes.
    header = struct.pack(">IIBBBBB", width, height, depth, color_type, 0, 0, interlace)
    return (
        _SIGNATURE
        + _chunk(b"IHDR", header)
        + _chunk(b"IDAT", zlib.compress(rows))
        + _chunk(b"IEND", b"")
    )


def _chunk(kind: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(kind + data)
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)


def centered(size: int = 16) -> tuple[int, int, int, int]:
    return (size // 4, size // 4, 3 * size // 4, 3 * size // 4)
