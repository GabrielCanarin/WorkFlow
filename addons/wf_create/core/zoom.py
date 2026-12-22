# Where a part sits in the framed subject, from the vision model's box or the part's mask, and the
# square around it that the editor draws from. A small part in a big frame (a necklace under spread
# wings) lost its details and the face its expression; from a close-up they kept them.
import re

_BOX = re.compile(r"(-?\d+(?:\.\d+)?)\D+(-?\d+(?:\.\d+)?)\D+(-?\d+(?:\.\d+)?)\D+(-?\d+(?:\.\d+)?)")
_SCALE = 1000
# A close-up is worth it only when it enlarges the part; past this share of the frame it would not.
_MAX_SHARE = 0.7
_MIN_SHARE = 0.2
# Under this, in the same grid, a part covers about one patch of what the vision model sees.
_SMALL = 50

Region = tuple[int, int, int]


def parse_box(text: str | None) -> tuple[float, float, float, float] | None:
    # The first four numbers, read as x1, y1, x2, y2 in the model's 0 to 1000 grid.
    found = _BOX.search(text or "")
    if found is None:
        return None
    x1, y1, x2, y2 = (float(value) for value in found.groups())
    if not (0 <= x1 < x2 <= _SCALE and 0 <= y1 < y2 <= _SCALE):
        return None
    return x1, y1, x2, y2


def reaches_below(text: str | None, other: str | None, ratio: float) -> bool:
    # Whether the first box is more than ratio times as tall as the second (hair and head).
    box, base = parse_box(text), parse_box(other)
    if box is None or base is None:
        return False
    return box[3] - box[1] > ratio * (base[3] - base[1])


def shows_small(text: str | None) -> bool:
    box = parse_box(text)
    return box is not None and max(box[2] - box[0], box[3] - box[1]) < _SMALL


def close_up(text: str | None, size: int, margin: float) -> Region | None:
    # The square (x, y, side) in pixels of a size-wide frame around the box, margin times its
    # longer side, or None when there is no box or the square would hardly enlarge the part.
    box = parse_box(text)
    if box is None:
        return None
    x1, y1, x2, y2 = (value * size / _SCALE for value in box)
    region = square((x1, y1, x2, y2), size, margin)
    return None if region[2] > _MAX_SHARE * size else region


def square(
    box: tuple[float, float, float, float], size: int, margin: float, least: float = _MIN_SHARE
) -> Region:
    # The square inside a size-wide frame around a box in its pixels: margin times the longer
    # side, at least that share of the frame and at most all of it.
    x1, y1, x2, y2 = box
    side = round(min(max(margin * max(x2 - x1, y2 - y1), least * size), size))
    x = round(min(max((x1 + x2 - side) / 2, 0), size - side))
    y = round(min(max((y1 + y2 - side) / 2, 0), size - side))
    return x, y, side
