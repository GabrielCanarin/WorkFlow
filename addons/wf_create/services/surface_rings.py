# Rings that keep the edge loops closed. A row of quads that misses its own start by a few rows
# winds around as a spiral; with one ring of a stretch held closed, the rows beside it close too.
# Rings are found by walking the direction field and keeping the walks that nearly come back.
from dataclasses import dataclass, field

import numpy
from mathutils.kdtree import KDTree

from .polylines import Line, point_tree, resampled, smoothed, tangents
from .surface_topology import Surface, cross, unit
from .surface_walks import Walkers

_WALKS = 1_500
_SHORTEST = 9.0
_BLUR = 8
_FROM_IRREGULAR = 1.2
# One ring is enough for the rows beside it; a thin rod has shorter stretches than a wide one.
_SPACING, _SPACING_SHARE, _MIN_SPACING = 14.0, 0.35, 4.0
_FROM_LINES = 2.5
_PARALLEL, _SQUARE = 0.8, 0.35
_CROSSING_ROOM, _OWN_ROOM = 1.5, 1.5
_MAX_RINGS = 60


@dataclass
class Kept:
    # The lines already on the surface, as points with the way each one runs.
    points: list[list[float]] = field(default_factory=list)
    along: list[list[float]] = field(default_factory=list)
    is_ring: list[bool] = field(default_factory=list)
    tree: KDTree | None = None

    def add(self, line: Line, is_ring: bool) -> None:
        self.points += line.points.tolist()
        self.along += tangents(line).tolist()
        self.is_ring += [is_ring] * len(line.points)
        self.tree = point_tree(numpy.array(self.points))

    def add_border(self, surface: Surface) -> None:
        # An open border is a ring already: the loops beside it close with it.
        ends = surface.points[surface.edges.border]
        if len(ends):
            self.points += ends.mean(axis=1).tolist()
            self.along += unit(ends[:, 1] - ends[:, 0]).tolist()
            self.is_ring += [True] * len(ends)
            self.tree = point_tree(numpy.array(self.points))

    def leaves_room_for(self, line: Line, spacing: float, quad: float) -> bool:
        if self.tree is None:
            return True
        for place, (x, y, z) in zip(line.points.tolist(), tangents(line).tolist(), strict=True):
            for _, index, distance in self.tree.find_range(place, spacing):
                u, v, w = self.along[index]
                alike = abs(x * u + y * v + z * w)
                if alike > _PARALLEL and (self.is_ring[index] or distance < _FROM_LINES * quad):
                    return False
                if alike > _SQUARE and distance < _CROSSING_ROOM * quad:
                    return False
        return True


def closed_rings(
    surface: Surface,
    directions: numpy.ndarray,
    irregular: numpy.ndarray,
    lines: list[Line],
    quad: float,
) -> list[Line]:
    # Only the new rings, with room between them, the lines and the irregular vertices.
    kept = Kept()
    kept.add_border(surface)
    for line in lines:
        kept.add(resampled(line, quad / 2), is_ring=False)
    apart = point_tree(surface.points[irregular]) if len(irregular) else None
    rings: list[Line] = []
    for walk in _closing_walks(surface, directions, quad):
        ring = smoothed(resampled(walk, quad / 2), _BLUR)
        if ring.length < _SHORTEST * quad:
            continue
        if apart and any(
            apart.find(place)[2] < _FROM_IRREGULAR * quad for place in ring.points.tolist()
        ):
            continue
        spacing = max(_MIN_SPACING * quad, min(_SPACING * quad, _SPACING_SHARE * ring.length))
        if not kept.leaves_room_for(ring, spacing, quad) or _meets_itself(ring, quad):
            continue
        rings.append(ring)
        kept.add(ring, is_ring=True)
        if len(rings) == _MAX_RINGS:
            break
    return rings


def _meets_itself(ring: Line, quad: float) -> bool:
    places = ring.points[:-1]
    count = len(places)
    tree = point_tree(places)
    # In samples of half a quad.
    beside = 2 * _OWN_ROOM + 2
    for index, place in enumerate(places.tolist()):
        for _, other, _ in tree.find_range(place, _OWN_ROOM * quad):
            steps = abs(index - other)
            if min(steps, count - steps) > beside:
                return True
    return False


def _closing_walks(surface: Surface, directions: numpy.ndarray, quad: float) -> list[Line]:
    # The shortest and best closed first. The seed is fixed: the same mesh gives the same quads.
    if surface.areas.sum() <= 0:
        return []
    chance = surface.areas / surface.areas.sum()
    amount = min(_WALKS, int((chance > 0).sum()))
    starts = numpy.random.default_rng(0).choice(len(chance), amount, replace=False, p=chance)
    walks = []
    for headings in (directions, cross(surface.normals, directions)):
        walks += Walkers(surface, headings, starts, quad, headings[starts]).closing()
    walks.sort(key=lambda walk: walk[0])
    return [line for _, line in walks]
