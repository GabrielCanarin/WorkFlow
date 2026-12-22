# The planes a mesh is mirrored over. Only the part on one side of every plane is made; the rest is
# its reflection.
from collections.abc import Sequence
from dataclasses import dataclass

AXES = "XYZ"
# The share of a mesh that has to match its own reflection for the axis to turn on by itself.
_ALIKE = 0.9
# With this much of the mesh matching, nobody can tell which side was kept.
_SAME = 0.99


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


def sides_differ(share: float) -> bool:
    return share < _SAME
