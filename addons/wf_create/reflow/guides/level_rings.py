# Level rings round what runs like a tube (arms, legs, handles). They lead the rows where the
# surface has no line of its own, so that these stay level round the limb and straight along it.
from collections.abc import Iterator
from dataclasses import dataclass

import numpy

from ...core.mirror import Plane
from ...services import solid
from ...services.polylines import Line, lengths_along, placed, smoothed
from ...services.surface_topology import triangle_tree
from ..limbs.terrain import Terrain, girth
from ..limbs.walks import LevelLoop, Walk, walks
from ..vectors import dots, unit
from .pieces import Piece
from .stretches import STEP, longest, opened, stretches
from .taken import Taken

# The limbs are looked for on a copy with so many triangles.
_PLAIN_COPY = 16_000
# As shares of the loop round a limb: how much longer the longest loop on it may be than the
# shortest, how long all others at the same level may be, how long the limb is at least and how much
# longer a loop between it and the end of the shape may be.
_SWELL, _BESIDE, _LEAST_LENGTH, _LONGER_BEFORE = 1.5, 0.15, 0.3, 1.35
# In quads: the shortest loop round a limb, and how many loops it has.
_LEAST_GIRTH, _LEAST_LOOPS = 10, 5
# As a share of the loop: two limbs whose middles are nearer are the same one.
_SAME = 0.17
# How many levels of a limb are tried for each quad of its length, and at least.
_LEVELS, _FEWEST_LEVELS = 2, 3
_FEWEST_POINTS, _FEWEST_PLACES = 8, 24
_ROUNDS = 12
# In quads: how far a ring stays from the lines that are there already and from the next one, and
# the shortest part of a ring that is kept.
_ROOM, _APART, _SHORTEST = 1.7, 15, 7
# From so many points before to so many behind a ring may turn no more than this cosine: where it
# leaves its own level sharply it climbs over something that lies on the limb.
_TURN_OVER, _SHARPEST = 5, 0.55
# In quads: a whole ring goes before all parts of others that are this much longer.
_WHOLE = 20
# In quads: how far apart rings of the two sides lie that are not the same.
_OTHER_RING = 4


@dataclass(frozen=True)
class _Limb:
    walk: Walk
    loops: list[LevelLoop]
    girth: float

    @property
    def length(self) -> float:
        return self.loops[-1].way - self.loops[0].way

    @property
    def middles(self) -> numpy.ndarray:
        return numpy.array([loop.middle for loop in self.loops])


def level_rings(
    points: numpy.ndarray,
    triangles: numpy.ndarray,
    quad: float,
    taken: Taken,
    plane: Plane,
) -> list[Piece]:
    # taken: the lines that are there already, no ring runs beside or across them. What is found on
    # one side goes for both.
    walls = triangle_tree(points, triangles)
    plain = solid.decimated(points, triangles, min(1.0, _PLAIN_COPY / len(triangles)))
    terrain = Terrain.of_triangles(plain[0], plain[1].astype(numpy.int64))
    found = []
    for limb in _limbs(terrain, quad):
        parts = [
            part
            for loop in _loops(terrain, limb, quad)
            for part in _parts(walls.nearest(_evenly(loop, quad))[0], taken, quad)
        ]
        found += _apart(parts, _APART * quad)
    one_side = [_above(ring, plane) for ring in found if _off_middle(ring, plane) > quad]
    kept = _apart(one_side, _OTHER_RING * quad)
    return kept + [ring.reflected(plane) for ring in kept]


def _limbs(terrain: Terrain, quad: float) -> list[_Limb]:
    # The stretches where the loop from an end of the shape is single and keeps its length, but for
    # what lies on the limb. The longest for its girth first, and each once.
    found = []
    for walk in walks(terrain, quad):
        for first, last in walk.stretches(_goes_on):
            loops = walk.loops[first : last + 1]
            limb = _Limb(walk, loops, float(numpy.median([loop.girth for loop in loops])))
            before = max((loop.girth for loop in walk.loops[:first]), default=0)
            if (
                limb.length > _LEAST_LENGTH * limb.girth
                and limb.girth > _LEAST_GIRTH * quad
                and len(loops) > _LEAST_LOOPS
                and before < _LONGER_BEFORE * limb.girth
            ):
                found.append(limb)
    kept: list[_Limb] = []
    for limb in sorted(found, key=lambda limb: -limb.length / limb.girth):
        middle = limb.loops[len(limb.loops) // 2].middle
        if not any(
            _nearest(other.middles, middle) < _SAME * max(limb.girth, other.girth) for other in kept
        ):
            kept.append(limb)
    return kept


def _goes_on(loops: list[LevelLoop]) -> bool:
    lengths, last = [loop.girth for loop in loops], loops[-1]
    return max(lengths) <= _SWELL * min(lengths) and last.beside <= _BESIDE * last.girth


def _nearest(points: numpy.ndarray, place: numpy.ndarray) -> float:
    return float(numpy.linalg.norm(points - place, axis=1).min())


def _loops(terrain: Terrain, limb: _Limb, quad: float) -> Iterator[numpy.ndarray]:
    first, last = limb.loops[0].level, limb.loops[-1].level
    count = max(_FEWEST_LEVELS, int(_LEVELS * limb.length / quad))
    for level in numpy.linspace(first, last, count):
        lines = terrain.level_lines.at(limb.walk.field, level)
        lines = [line for line in lines if len(line) > _FEWEST_POINTS]
        if lines:
            yield max(lines, key=girth)


def _evenly(loop: numpy.ndarray, quad: float) -> numpy.ndarray:
    # The closed loop in even steps, evened a little.
    whole = numpy.concatenate((loop, loop[:1]))
    lengths = lengths_along(whole)
    count = max(_FEWEST_PLACES, int(lengths[-1] / (STEP * quad)))
    even = placed(numpy.arange(count) / count * lengths[-1], lengths, whole)
    return smoothed(Line(numpy.concatenate((even, even[:1])), True), _ROUNDS).points[:-1]


def _parts(ring: numpy.ndarray, taken: Taken, quad: float) -> list[Piece]:
    # The ring where nothing is in its way.
    ahead = unit(numpy.roll(ring, -_TURN_OVER, axis=0) - ring)
    behind = unit(ring - numpy.roll(ring, _TURN_OVER, axis=0))
    free = taken.free(ring, _ROOM * quad) & (dots(ahead, behind) > _SHARPEST)
    if free.all():
        return [Piece(len(ring) * STEP + _WHOLE, ring, True)]
    ring, free = opened(ring, free)
    return [
        Piece((end - start) * STEP, ring[start:end], False)
        for start, end in stretches(free)
        if (end - start) * STEP >= _SHORTEST
    ]


def _apart(rings: list[Piece], room: float) -> list[Piece]:
    # The ones worth the most first, each where it is free of those before it.
    kept: list[Piece] = []
    taken = Taken()
    for ring in sorted(rings, key=lambda ring: -ring.worth):
        free = taken.free(ring.points, room)
        if not free.any() or (ring.closed and not free.all()):
            continue
        start, end = longest(stretches(free))
        if (end - start) * STEP >= _SHORTEST:
            kept.append(Piece(ring.worth, ring.points[start:end], ring.closed))
            taken.add(kept[-1].points)
    return kept


def _off_middle(ring: Piece, plane: Plane) -> float:
    return abs(ring.points[:, 0].mean() - plane.place)


def _above(ring: Piece, plane: Plane) -> Piece:
    # On the upper side of the plane, and there the longest is worth the most.
    if ring.points[:, 0].mean() <= plane.place:
        ring = ring.reflected(plane)
    return Piece(len(ring.points), ring.points, ring.closed)
