# Rings that keep the edge loops closed. A row of quads that misses its own start by a few rows
# winds around as a spiral; with one ring of a stretch held closed, the rows beside it close too.
# Rings are found by walking the direction field and keeping the walks that nearly come back.
from dataclasses import dataclass, field

import numpy
from mathutils.kdtree import KDTree

from .polylines import Line, point_tree, resampled, smoothed, tangents
from .surface_topology import Surface, cross, unit

_WALKS = 1_500
_LONGEST = 250.0
_STEPS_PER_QUAD = 4
# How far from its start a walk may pass and still be bent into a ring.
_MISS_SHARE, _MAX_MISS = 0.06, 2.5
_MISS_PENALTY = 8.0
_SHORTEST = 9.0
_BLUR = 8
_SAME_WAY, _SOONEST = 0.9, 6.0
_FROM_IRREGULAR = 1.2
# One ring is enough for the rows beside it; a thin rod has shorter stretches than a wide one.
_SPACING, _SPACING_SHARE, _MIN_SPACING = 14.0, 0.35, 4.0
_FROM_LINES = 2.5
_PARALLEL, _SQUARE = 0.8, 0.35
_CROSSING_ROOM, _OWN_ROOM = 1.5, 1.5
_MAX_RINGS = 60


@dataclass
class _Kept:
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


def closed_rings(  # noqa: PLR0913 - the surface, what is on it and the room to leave
    surface: Surface,
    directions: numpy.ndarray,
    irregular: numpy.ndarray,
    lines: list[Line],
    quad: float,
    *,
    room: float = 1.0,
) -> list[Line]:
    # Only the new rings, with room between them, the lines and the irregular vertices. With a
    # `room` of 2 they are twice as far apart.
    kept = _Kept()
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
        spacing = min(_SPACING * quad, _SPACING_SHARE * ring.length)
        spacing = room * max(_MIN_SPACING * quad, spacing)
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
        walks += _Walkers(surface, headings, starts, quad).closing()
    walks.sort(key=lambda walk: walk[0])
    return [line for _, line in walks]


class _Walkers:
    # Every walk takes one triangle per step, all of them at once.
    def __init__(
        self, surface: Surface, directions: numpy.ndarray, starts: numpy.ndarray, quad: float
    ) -> None:
        edges = surface.edges
        self._surface = surface
        self._directions = directions
        self._quad = quad
        # Three rows per triangle, one for each corner and the side that leaves it.
        self._corners = surface.points[surface.triangles.ravel()]
        self._sides = surface.points[numpy.roll(surface.triangles, -1, axis=1).ravel()]
        self._sides -= self._corners
        self._outward = cross(self._sides, numpy.repeat(surface.normals, 3, axis=0))
        self._beyond = numpy.full((len(surface.triangles), 3), -1)
        self._beyond[edges.left, edges.left_corner] = edges.right
        self._beyond[edges.right, edges.right_corner] = edges.left
        self._faces = starts.copy()
        self._origin = surface.points[surface.triangles[starts]].mean(axis=1)
        self._place = self._origin.copy()
        self._first_heading = directions[starts]
        self._heading = self._first_heading.copy()
        self._entered = numpy.full(len(starts), -1)
        self._length = numpy.zeros(len(starts))
        self._trail = [self._place.copy()]

    def closing(self) -> list[tuple[float, Line]]:
        going = numpy.arange(len(self._faces))
        closed = []
        for step in range(int(_LONGEST * _STEPS_PER_QUAD)):
            going, side, landed = self._leave(going)
            if not len(going):
                break
            arrived, miss = self._arrivals(going, landed)
            closed += [
                (float(self._length[walk] + _MISS_PENALTY * lost), int(walk), step)
                for walk, lost in zip(going[arrived], miss[arrived], strict=True)
            ]
            self._enter(going, side, landed)
            going = going[~arrived & (self._length[going] < _LONGEST * self._quad)]
        path = numpy.array(self._trail)
        return [
            (cost, Line(numpy.concatenate((path[: step + 1, walk], path[:1, walk])), True))
            for cost, walk, step in closed
        ]

    def _leave(self, going: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
        # The side each walk leaves its triangle through, and the point on it.
        here = self._faces[going]
        place, heading = _rows(self._place, going), _rows(self._heading, going)
        nearest = numpy.full(len(going), numpy.inf)
        side = numpy.full(len(going), -1)
        for corner in range(3):
            outward = _rows(self._outward, 3 * here + corner)
            speed = _dot(outward, heading)
            gap = _dot(_rows(self._corners, 3 * here + corner) - place, outward)
            distance = gap / numpy.where(speed > 1e-30, speed, 1.0)
            nearer = (speed > 1e-30) & (self._entered[going] != corner) & (distance < nearest)
            nearest = numpy.where(nearer, numpy.maximum(distance, 0), nearest)
            side = numpy.where(nearer, corner, side)
        leaving = (side >= 0) & (self._beyond[here, side] >= 0)
        going, side, here = going[leaving], side[leaving], here[leaving]
        landed = place[leaving] + nearest[leaving, None] * heading[leaving]
        start, edge = _rows(self._corners, 3 * here + side), _rows(self._sides, 3 * here + side)
        # Never on a corner, where the next triangle would not be the one across the side.
        along = _dot(landed - start, edge) / (_dot(edge, edge) + 1e-30)
        return going, side, start + numpy.clip(along, 0.02, 0.98)[:, None] * edge

    def _arrivals(
        self, going: numpy.ndarray, landed: numpy.ndarray
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        # The walks that pass by their own start, going the same way, and by how much they miss it.
        place = _rows(self._place, going)
        moved = landed - place
        distance = numpy.linalg.norm(moved, axis=1) + 1e-30
        back = _rows(self._origin, going) - place
        share = _dot(back, moved) / distance**2
        miss = numpy.linalg.norm(back - numpy.clip(share, 0, 1)[:, None] * moved, axis=1)
        alike = _dot(moved, _rows(self._first_heading, going)) / distance
        walked = self._length[going]
        near = miss < numpy.minimum(_MISS_SHARE * walked, _MAX_MISS * self._quad)
        passed = (share >= 0) & (share <= 1) & (alike > _SAME_WAY)
        return near & passed & (walked > _SOONEST * self._quad), miss

    def _enter(self, going: numpy.ndarray, side: numpy.ndarray, landed: numpy.ndarray) -> None:
        previous = self._faces[going]
        following = self._beyond[previous, side]
        self._length[going] += numpy.linalg.norm(landed - _rows(self._place, going), axis=1)
        self._place[going], self._faces[going] = landed, following
        self._entered[going] = numpy.argmax(
            _rows(self._beyond, following) == previous[:, None], axis=1
        )
        self._heading[going] = _turned(
            _rows(self._heading, going),
            _rows(self._surface.normals, following),
            _rows(self._directions, following),
        )
        self._trail.append(self._place.copy())


def _rows(values: numpy.ndarray, chosen: numpy.ndarray) -> numpy.ndarray:
    # Three times faster than values[chosen].
    return values.take(chosen, axis=0)


def _dot(first: numpy.ndarray, second: numpy.ndarray) -> numpy.ndarray:
    # Adding up along so short an axis is several times slower.
    product = first * second
    return product[:, 0] + product[:, 1] + product[:, 2]


def _turned(
    heading: numpy.ndarray, normals: numpy.ndarray, directions: numpy.ndarray
) -> numpy.ndarray:
    # Of the four ways the new triangle offers, the one that keeps going straight.
    flat = heading - normals * _dot(heading, normals)[:, None]
    square = cross(normals, directions)
    ahead, aside = _dot(flat, directions), _dot(flat, square)
    straight = numpy.abs(ahead) > numpy.abs(aside)
    return unit(
        numpy.where(
            straight[:, None],
            numpy.sign(ahead)[:, None] * directions,
            numpy.sign(aside)[:, None] * square,
        )
    )
