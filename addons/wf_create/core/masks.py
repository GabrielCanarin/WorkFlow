# The black and white masks the engine saves as PNG, read with the standard library alone: where a
# part is in the picture, how big it is and how much two of them overlap. A row is one integer with
# a bit per pixel, so counting and comparing stay fast without numpy.
import struct
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate
from operator import or_

_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_CHANNELS = {0: 1, 2: 3, 4: 2, 6: 4}
_HALF = 128
_DEPTH = 8
_COLORS = 3

Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class Mask:
    width: int
    height: int
    # Bit x of row y is set where the pixel is on.
    rows: tuple[int, ...]

    @property
    def area(self) -> int:
        return sum(row.bit_count() for row in self.rows)

    @property
    def box(self) -> Box | None:
        # (left, top, right, bottom) around the pixels that are on, right and bottom excluded.
        lit = [y for y, row in enumerate(self.rows) if row]
        if not lit:
            return None
        every = 0
        for row in self.rows:
            every |= row
        left = (every & -every).bit_length() - 1
        return left, lit[0], every.bit_length(), lit[-1] + 1

    def shared(self, other: "Mask") -> float:
        # Intersection over union: 1.0 for the same mask, 0.0 for masks that never meet.
        if (self.width, self.height) != (other.width, other.height):
            raise ValueError(
                "Masks must be the same size, got "
                f"{self.width}x{self.height} and {other.width}x{other.height}."
            )
        both = self.overlap(other)
        either = sum((a | b).bit_count() for a, b in zip(self.rows, other.rows, strict=True))
        return both / either if either else 0.0

    def overlap(self, other: "Mask") -> int:
        return sum((a & b).bit_count() for a, b in zip(self.rows, other.rows, strict=True))

    def both(self, other: "Mask") -> "Mask":
        return self._with(a & b for a, b in zip(self.rows, other.rows, strict=True))

    def minus(self, other: "Mask") -> "Mask":
        return self._with(a & ~b for a, b in zip(self.rows, other.rows, strict=True))

    def joined(self, other: "Mask") -> "Mask":
        return self._with(a | b for a, b in zip(self.rows, other.rows, strict=True))

    def pieces(self) -> list["Mask"]:
        # The groups of pixels that touch, diagonally too, biggest first. Each grows from one
        # pixel inside the rest of the mask until it stops growing.
        rest = list(self.rows)
        found = []
        while any(rest):
            top = next(y for y, row in enumerate(rest) if row)
            piece = self._with(row & -row if y == top else 0 for y, row in enumerate(rest))
            while True:
                spread = piece.grown(1).both(self._with(rest))
                if spread == piece:
                    break
                piece = spread
            rest = [a & ~b for a, b in zip(rest, piece.rows, strict=True)]
            found.append(piece)
        return sorted(found, key=lambda piece: piece.area, reverse=True)

    def enlarged(self, times: int) -> "Mask":
        # The same mask over a picture that many times as big.
        dot = (1 << times) - 1
        wide = (
            sum(dot << x * times for x in range(row.bit_length()) if row >> x & 1)
            for row in self.rows
        )
        rows = tuple(row for row in wide for _ in range(times))
        return Mask(self.width * times, self.height * times, rows)

    def inverted(self) -> "Mask":
        whole = (1 << self.width) - 1
        return self._with(row ^ whole for row in self.rows)

    def grown(self, pixels: int) -> "Mask":
        # Spread over the neighbours, diagonal ones too, once per pixel.
        whole = (1 << self.width) - 1
        rows = list(self.rows)
        for _ in range(pixels):
            wide = [(row | row << 1 | row >> 1) & whole for row in rows]
            rows = [a | b | c for a, b, c in zip([0, *wide], wide, [*wide[1:], 0], strict=False)]
        return self._with(rows)

    def shrunk(self, pixels: int) -> "Mask":
        rows = list(self.rows)
        for _ in range(pixels):
            thin = [row & row << 1 & row >> 1 for row in rows]
            rows = [a & b & c for a, b, c in zip([0, *thin], thin, [*thin[1:], 0], strict=False)]
        return self._with(rows)

    def filled(self) -> "Mask":
        # Also on between two pixels of one row or one column: the gaps between the pieces of a
        # part, without the corners a bounding box would add around a slanted one.
        above = accumulate(self.rows, or_)
        below = reversed(list(accumulate(reversed(self.rows), or_)))
        return self._with(
            _span(row) | (up & down) for row, up, down in zip(self.rows, above, below, strict=True)
        )

    def _with(self, rows: object) -> "Mask":
        return Mask(self.width, self.height, tuple(rows))


def _span(row: int) -> int:
    # Every bit from the lowest to the highest one that is set.
    return ((1 << row.bit_length()) - 1) & ~((row & -row) - 1) if row else 0


def darker(brightness: Sequence[bytes], limit: int) -> Mask:
    # On where a picture is darker than the limit.
    rows = (sum(1 << x for x, value in enumerate(row) if value < limit) for row in brightness)
    return Mask(len(brightness[0]), len(brightness), tuple(rows))


def read_mask(data: bytes) -> Mask:
    # On where the first channel of an 8 bit PNG is over half.
    width, height, lanes = _lanes(data, colors=False)
    rows = (sum(1 << x for x, value in enumerate(first) if value >= _HALF) for (first,) in lanes)
    return Mask(width, height, tuple(rows))


def read_brightness(data: bytes) -> tuple[bytes, ...]:
    # Each pixel of an 8 bit PNG as the mean of its colors, row by row.
    _, _, lanes = _lanes(data, colors=True)
    return tuple(
        bytes(sum(values) // len(values) for values in zip(*colors, strict=True))
        for colors in lanes
    )


def _lanes(data: bytes, colors: bool) -> tuple[int, int, list[list[bytes]]]:
    # The size of the picture and, per row, its first channel or its three colors. The row
    # filters work on each channel alone, so only those channels are rebuilt.
    width, height, channels, packed = _chunks(data)
    raw = zlib.decompress(packed)
    stride = 1 + width * channels
    if len(raw) < height * stride:
        raise ValueError(f"The PNG is cut short: {len(raw)} bytes for {width}x{height} pixels.")
    count = _COLORS if colors and channels >= _COLORS else 1
    rows = []
    above = [bytes(width)] * count
    for y in range(height):
        start = y * stride
        above = [
            _unfiltered(raw[start], raw[start + 1 + channel : start + stride : channels], up)
            for channel, up in enumerate(above)
        ]
        rows.append(above)
    return width, height, rows


def mask_png(mask: Mask) -> bytes:
    # A gray PNG, white where the mask is on.
    lines = bytearray()
    for row in mask.rows:
        lines.append(0)
        lines += bytes(255 if row >> x & 1 else 0 for x in range(mask.width))
    header = struct.pack(">IIBBBBB", mask.width, mask.height, 8, 0, 0, 0, 0)
    return (
        _SIGNATURE
        + _chunk(b"IHDR", header)
        + _chunk(b"IDAT", zlib.compress(bytes(lines)))
        + _chunk(b"IEND", b"")
    )


def _chunk(kind: bytes, body: bytes) -> bytes:
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


def _chunks(data: bytes) -> tuple[int, int, int, bytes]:
    if not data.startswith(_SIGNATURE):
        raise ValueError(f"The mask is not a PNG file: it starts with {data[:8]!r}.")
    header = None
    packed = bytearray()
    at = len(_SIGNATURE)
    while at + 8 <= len(data):
        (length,) = struct.unpack(">I", data[at : at + 4])
        kind = data[at + 4 : at + 8]
        body = data[at + 8 : at + 8 + length]
        if kind == b"IHDR":
            header = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            packed += body
        at += 12 + length
    if header is None:
        raise ValueError("The mask is not a PNG file: it has no header.")
    width, height, depth, color_type, _, _, interlace = header
    if depth != _DEPTH or color_type not in _CHANNELS:
        raise ValueError(
            f"Only 8 bit gray or color PNG masks are read, got {depth} bit type {color_type}."
        )
    if interlace:
        raise ValueError("An interlaced PNG mask cannot be read.")
    return width, height, _CHANNELS[color_type], bytes(packed)


def _unfiltered(kind: int, lane: bytes, above: bytes) -> bytes:
    match kind:
        case 0:
            return lane
        case 1:
            return bytes(accumulate(lane, lambda left, value: (left + value) & 255))
        case 2:
            return bytes((value + up) & 255 for value, up in zip(lane, above, strict=True))
        case 3:
            row = bytearray(lane)
            left = 0
            for index, up in enumerate(above):
                left = row[index] = (row[index] + (left + up) // 2) & 255
            return bytes(row)
        case 4:
            row = bytearray(lane)
            left = corner = 0
            for index, up in enumerate(above):
                left = row[index] = (row[index] + _paeth(left, up, corner)) & 255
                corner = up
            return bytes(row)
    raise ValueError(f"Unknown PNG row filter {kind}.")


def _paeth(left: int, up: int, corner: int) -> int:
    estimate = left + up - corner
    to_left, to_up, to_corner = abs(estimate - left), abs(estimate - up), abs(estimate - corner)
    if to_left <= to_up and to_left <= to_corner:
        return left
    return up if to_up <= to_corner else corner
