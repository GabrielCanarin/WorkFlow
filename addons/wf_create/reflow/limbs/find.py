# The limbs of a mesh: closed loops round the shape, short against the way along it, one after the
# other. Where both sides are alike a limb and the one across from it belong together.
from dataclasses import dataclass

import numpy

from ..shape import Shape
from .terrain import Terrain
from .walks import LevelLoop, Walk, walk_from, walks

# From one loop to the next, looking back over this share of its length and at least so many loops:
# how much longer or shorter it may be for the way between, and in quads besides.
_LOOK_BACK, _LEAST_BACK, _SLOPE, _SLACK = 0.15, 3, 1.9, 0.5
# How much of the shape may lie beside the loop, as a share of it.
_BESIDE = 0.15
# How long a limb is at least as a share of its girth and in loops, how many quads go round it, and
# how much thicker than it the end may be that it hangs on.
_LEAST_LENGTH, _LEAST_LOOPS, _LEAST_GIRTH, _THICKER_END = 0.33, 5, 10, 1.35
# Two limbs whose middles are closer than this share of a girth are one.
_SAME = 0.35 / 3.14 * 1.5
# How far, as a share of a girth and in quads, the limb across may lie from where it should.
_ACROSS, _ACROSS_START = 0.25, 2
_LEAST_TWIN_LOOPS = 4


@dataclass(frozen=True)
class Limb:
    end: int
    # The field that rises from the end, and the levels between which the limb lies.
    field: numpy.ndarray
    first_level: float
    last_level: float
    girth: float
    length: float
    # The middle of each loop.
    middles: numpy.ndarray

    @classmethod
    def of(cls, walk: Walk, first: int, last: int, girth: float) -> "Limb":
        loops = walk.loops[first : last + 1]
        return cls(
            walk.end,
            walk.field,
            loops[0].level,
            loops[-1].level,
            girth,
            loops[-1].way - loops[0].way,
            numpy.array([loop.middle for loop in loops]),
        )

    @property
    def middle(self) -> numpy.ndarray:
        return self.middles.mean(axis=0)


def limbs_of(terrain: Terrain, quad: float) -> list[Limb]:
    found = []
    for walk in walks(terrain, quad):
        for first, last in walk.stretches(lambda loops: _goes_on(loops, quad)):
            girth = float(numpy.median([loop.girth for loop in walk.loops[first : last + 1]]))
            limb = Limb.of(walk, first, last, girth)
            before = max((loop.girth for loop in walk.loops[:first]), default=0)
            if (
                limb.length > _LEAST_LENGTH * girth
                and girth > _LEAST_GIRTH * quad
                and last - first >= _LEAST_LOOPS
                and before < _THICKER_END * girth
            ):
                found.append(limb)
    return _each_once(found)


def _goes_on(loops: list[LevelLoop], quad: float) -> bool:
    *_, last, after = loops
    back = max(_LEAST_BACK, int(_LOOK_BACK * last.girth / quad))
    before = loops[max(0, len(loops) - 1 - back)]
    change = abs(after.girth - before.girth)
    return (
        change <= _SLOPE * (after.way - before.way) + _SLACK * quad
        and after.beside <= _BESIDE * after.girth
    )


def _each_once(limbs: list[Limb]) -> list[Limb]:
    # The same stretch seen from two ends is kept once, the longer.
    kept: list[Limb] = []
    for limb in sorted(limbs, key=lambda limb: -limb.length / limb.girth):
        middle = limb.middles[len(limb.middles) // 2]
        if not any(
            numpy.linalg.norm(other.middles - middle, axis=1).min()
            < _SAME * max(limb.girth, other.girth)
            for other in kept
        ):
            kept.append(limb)
    return kept


def with_twins(limbs: list[Limb], terrain: Terrain, shape: Shape) -> list[tuple[Limb, ...]]:
    # Each limb with the one across from it, where there is one.
    groups, taken = [], set()
    for number, limb in enumerate(limbs):
        if number in taken:
            continue
        taken.add(number)
        place = shape.mirrored(limb.middle)
        others = [
            (float(numpy.linalg.norm(other.middle - place)), at)
            for at, other in enumerate(limbs)
            if at not in taken
        ]
        away, nearest = min(others, default=(numpy.inf, -1))
        if away < _ACROSS * limb.girth:
            taken.add(nearest)
            groups.append((limb, limbs[nearest]))
        else:
            twin = _twin_of(limb, terrain, shape)
            groups.append((limb, twin) if twin else (limb,))
    return groups


def _twin_of(limb: Limb, terrain: Terrain, shape: Shape) -> Limb | None:
    # The same limb on the other side when it was only seen on one.
    across = shape.mirrored(terrain.points[limb.end])
    places = terrain.points[terrain.used]
    end = int(terrain.used[numpy.linalg.norm(places - across, axis=1).argmin()])
    walk = walk_from(terrain, end, shape.quad)
    if not walk.loops:
        return None
    middles = numpy.array([loop.middle for loop in walk.loops])
    tips = shape.mirrored(limb.middles[[0, -1]])
    first, last = (int(numpy.linalg.norm(middles - tip, axis=1).argmin()) for tip in tips)
    off = numpy.linalg.norm(middles[first] - tips[0])
    if last - first < _LEAST_TWIN_LOOPS or off > _ACROSS_START * shape.quad:
        return None
    return Limb.of(walk, first, last, limb.girth)
