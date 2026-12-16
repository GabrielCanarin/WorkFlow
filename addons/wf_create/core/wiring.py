# Where the sockets of a canvas card sit, which one the mouse is on and where a card added from a
# dropped wire goes. Blender exposes no socket positions to Python, so they are worked out from the
# card's box and Blender's node layout.
from dataclasses import dataclass

# Blender's node layout at UI scale 1, in view units, measured on Blender 5.3.
HEADER = 35.0  # from the top of a card to the centre of its first output
ROW = 22.0  # from one socket to the next
FOOT = 13.0  # from the bottom of a card to the centre of its last input
# A socket catches the mouse a little outside the card edge and over its name inside.
REACH_OUT = 14.0
REACH_IN = 40.0
REACH_Y = 11.0
# A card added from a dropped wire puts its header under the mouse.
DROP_TOP = 12.0

Point = tuple[float, float]


@dataclass(frozen=True)
class Box:
    """A card on screen in view units, with the kinds of its shown sockets from top to bottom."""

    left: float
    bottom: float
    right: float
    top: float
    outputs: tuple[str, ...] = ()
    inputs: tuple[str, ...] = ()


@dataclass(frozen=True)
class SocketHit:
    card: int
    is_output: bool
    index: int


def socket_point(box: Box, is_output: bool, index: int, scale: float) -> Point:
    # Outputs sit in rows under the header and inputs in rows at the foot, with the card's
    # buttons between them.
    if is_output:
        return box.right, box.top - (HEADER + ROW * index) * scale
    rows_below = len(box.inputs) - 1 - index
    return box.left, box.bottom + (FOOT + ROW * rows_below) * scale


def socket_at(boxes: list[Box], point: Point, scale: float) -> SocketHit | None:
    x, y = point
    best: tuple[float, SocketHit] | None = None
    for card, box in enumerate(boxes):
        if not box.bottom <= y <= box.top:
            continue
        sides = (
            (True, box.outputs, box.right - REACH_IN * scale, box.right + REACH_OUT * scale),
            (False, box.inputs, box.left - REACH_OUT * scale, box.left + REACH_IN * scale),
        )
        for is_output, kinds, low, high in sides:
            if not low <= x <= high:
                continue
            for index in range(len(kinds)):
                gap = abs(socket_point(box, is_output, index, scale)[1] - y)
                if gap <= REACH_Y * scale and (best is None or gap < best[0]):
                    best = (gap, SocketHit(card, is_output, index))
    return best[1] if best else None


def card_at(boxes: list[Box], point: Point, scale: float) -> int | None:
    # The card drawn on top wins, and Blender draws the last card on top.
    x, y = point
    for card in reversed(range(len(boxes))):
        box = boxes[card]
        if (
            box.left - REACH_OUT * scale <= x <= box.right + REACH_OUT * scale
            and box.bottom <= y <= box.top
        ):
            return card
    return None


def matching_socket(
    box: Box, kind: str, want_output: bool, point: Point, scale: float
) -> int | None:
    # The socket of that kind nearest the mouse on the side the wire needs.
    kinds = box.outputs if want_output else box.inputs
    options = [index for index, item in enumerate(kinds) if item == kind]
    if not options:
        return None
    return min(
        options, key=lambda index: abs(socket_point(box, want_output, index, scale)[1] - point[1])
    )


def new_card_location(drop: Point, width: float, from_output: bool, scale: float) -> Point:
    # A card fed by the wire grows to the right of the drop, one feeding it grows to the left.
    x, y = drop
    left = x if from_output else x - width
    return left / scale, y / scale + DROP_TOP


def wire_points(start: Point, end: Point, steps: int = 24) -> list[Point]:
    # A curve that leaves the start socket sideways, like Blender's own wires. A wire pulled from
    # an input starts on the left, so it is drawn from its far end to keep the same bend.
    (x0, y0), (x1, y1) = start, end
    bend = max(abs(x1 - x0) * 0.5, 30.0)
    points = []
    for step in range(steps + 1):
        t = step / steps
        u = 1.0 - t
        x = u**3 * x0 + 3 * u * u * t * (x0 + bend) + 3 * u * t * t * (x1 - bend) + t**3 * x1
        y = u**3 * y0 + 3 * u * u * t * y0 + 3 * u * t * t * y1 + t**3 * y1
        points.append((x, y))
    return points
