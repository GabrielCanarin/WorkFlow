# Quick checks on the tiny copy of each drawn part, with no AI: an empty picture, a part cut by
# the border (or a neighbour's piece left at the edge), and skin left inside a worn item. Real PC
# tests: a vision-model judge passed skin and leftovers that these pixel counts caught.
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

from .part_prompts import Kind, Role, Subject, part_role

_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_CHANNELS = {2: 3, 6: 4}
# Near-white is background; the editor paints the background a little off-white.
_BACKGROUND = 235
_MIN_FOREGROUND = 0.003
_MAX_EDGE = 0.02
_MIN_SKIN = 0.025
_SKIN_RATIO = 2.0


@dataclass(frozen=True)
class Pixels:
    width: int
    height: int
    rgb: bytes


@dataclass(frozen=True)
class Stats:
    foreground: float
    edge: float
    skin: float


def read_png(path: Path) -> Pixels:
    data = path.read_bytes()
    if not data.startswith(_SIGNATURE):
        raise ValueError(f"Not a PNG file: {path}.")
    width = height = channels = 0
    compressed = bytearray()
    offset = len(_SIGNATURE)
    while offset + 8 <= len(data):
        length, kind = struct.unpack(">I4s", data[offset : offset + 8])
        body = data[offset + 8 : offset + 8 + length]
        offset += 12 + length
        if kind == b"IHDR":
            width, height, depth, color, _, _, interlace = struct.unpack(">IIBBBBB", body)
            if depth != 8 or color not in _CHANNELS or interlace:
                raise ValueError(f"Unsupported PNG (depth {depth}, color {color}): {path}.")
            channels = _CHANNELS[color]
        elif kind == b"IDAT":
            compressed += body
        elif kind == b"IEND":
            break
    if not channels:
        raise ValueError(f"PNG without a header: {path}.")
    rows = _unfilter(zlib.decompress(bytes(compressed)), width, height, channels)
    rgb = rows if channels == 3 else bytes(b for i, b in enumerate(rows) if i % 4 != 3)
    return Pixels(width, height, rgb)


def _unfilter(raw: bytes, width: int, height: int, channels: int) -> bytes:
    stride = width * channels
    out = bytearray(stride * height)
    previous = bytearray(stride)
    for y in range(height):
        start = y * (stride + 1)
        kind = raw[start]
        row = bytearray(raw[start + 1 : start + 1 + stride])
        for x in range(stride):
            left = row[x - channels] if x >= channels else 0
            up = previous[x]
            corner = previous[x - channels] if x >= channels else 0
            if kind == 1:
                row[x] = (row[x] + left) & 0xFF
            elif kind == 2:
                row[x] = (row[x] + up) & 0xFF
            elif kind == 3:
                row[x] = (row[x] + (left + up) // 2) & 0xFF
            elif kind == 4:
                row[x] = (row[x] + _paeth(left, up, corner)) & 0xFF
            elif kind != 0:
                raise ValueError(f"Unknown PNG filter {kind}.")
        out[y * stride : (y + 1) * stride] = row
        previous = row
    return bytes(out)


def _paeth(left: int, up: int, corner: int) -> int:
    guess = left + up - corner
    to_left, to_up, to_corner = abs(guess - left), abs(guess - up), abs(guess - corner)
    if to_left <= to_up and to_left <= to_corner:
        return left
    return up if to_up <= to_corner else corner


def stats(pixels: Pixels) -> Stats:
    width, height, rgb = pixels.width, pixels.height, pixels.rgb
    foreground = skin = 0
    border = [0, 0, 0, 0]
    for index in range(width * height):
        red, green, blue = rgb[3 * index], rgb[3 * index + 1], rgb[3 * index + 2]
        if min(red, green, blue) >= _BACKGROUND:
            continue
        foreground += 1
        skin += _is_skin(red, green, blue)
        y, x = divmod(index, width)
        border[0] += y == 0
        border[1] += y == height - 1
        border[2] += x == 0
        border[3] += x == width - 1
    edge = max(border[0] / width, border[1] / width, border[2] / height, border[3] / height)
    return Stats(foreground / (width * height), edge, skin / foreground if foreground else 0.0)


def _is_skin(red: int, green: int, blue: int) -> bool:
    chroma_blue = 128 - 0.168736 * red - 0.331264 * green + 0.5 * blue
    chroma_red = 128 + 0.5 * red - 0.418688 * green - 0.081312 * blue
    return (
        138 < chroma_red < 173
        and 77 < chroma_blue < 127
        and red > green
        and red > blue
        and red - min(green, blue) > 15
    )


def failed(name: str, subject: Subject, images: list[Stats]) -> list[int]:
    # Skin is only judged against the part's other variations: wood, rust or leather look like
    # skin, but they look alike in every variation, while left-over skin shows in only some.
    skin_check = subject.kind is not Kind.OBJECT and part_role(name) is Role.ITEM
    least_skin = min((image.skin for image in images), default=0.0)
    return [
        index
        for index, image in enumerate(images)
        if image.foreground < _MIN_FOREGROUND
        or image.edge > _MAX_EDGE
        or (
            skin_check
            and len(images) > 1
            and image.skin > _MIN_SKIN
            and image.skin > _SKIN_RATIO * least_skin
        )
    ]
