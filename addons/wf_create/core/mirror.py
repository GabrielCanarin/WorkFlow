# The planes a mesh is mirrored over. Only the part on one side of every plane is made; the rest is
# its reflection.
from collections.abc import Sequence
from dataclasses import dataclass

Point = tuple[float, float, float]

AXES = "XYZ"
# The setting of each axis that says which side is kept, and its two values.
KEPT_SIDE = ("keep_x", "keep_y", "keep_z")
ABOVE = "ABOVE"
BELOW = "BELOW"
# The share of a mesh that has to match its own reflection for the axis to turn on by itself.
_ALIKE = 0.9
_UP = 2
# Shares of the longest side of the mesh.
_ARROW_HALF = 0.1
_ARROW_WING = 0.025
_ARROW_GAP = 0.05


@dataclass(frozen=True)
class Plane:
    # Across which axis, where along it, and the side that is kept: 1 above, -1 below.
    axis: int
    place: float
    side: int = 1


def part_quads(target_quads: int, planes: Sequence[Plane]) -> int:
    return max(1, round(target_quads / 2 ** len(planes)))


def mirrors_itself(share: float) -> bool:
    return share >= _ALIKE


def arrow(plane: Plane, low: Sequence[float], high: Sequence[float]) -> list[Point]:
    # Pairs of points, one for each stroke: from the side that is kept to the one made from it,
    # just outside the box the mesh fills.
    longest = max(top - bottom for bottom, top in zip(low, high, strict=True))
    beyond = 0 if plane.axis == _UP else _UP
    middle = [(bottom + top) / 2 for bottom, top in zip(low, high, strict=True)]
    middle[plane.axis] = plane.place
    middle[beyond] = high[beyond] + longest * _ARROW_GAP

    def at(along: float, across: int = beyond, out: float = 0.0) -> Point:
        point = list(middle)
        point[plane.axis] += along * plane.side * longest
        point[across] += out * longest
        return (point[0], point[1], point[2])

    tip = at(-_ARROW_HALF)
    strokes = [at(_ARROW_HALF), tip]
    for across in range(len(AXES)):
        if across != plane.axis:
            for out in (-_ARROW_WING, _ARROW_WING):
                strokes += [tip, at(_ARROW_WING - _ARROW_HALF, across, out)]
    return strokes
