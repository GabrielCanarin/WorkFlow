# The tubes that were taken off a shape, laid as closed pieces of their own: rings across the line,
# closer in a bend, and a block of quads at each end. An end that is not free goes on into the body
# and stops under its skin.
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import NamedTuple, Self

import numpy

from ...services.polylines import lengths_along, placed
from ...services.surface_fit import folded_vertices
from ...services.surface_topology import Walls, triangle_tree
from ..crossing import crossing_quads
from ..quad_mesh import QuadMesh
from ..vectors import dots
from .blocks import quads_between, rim_of_block
from .centre_line import across, carried, ring_places, smoothed, ways_ahead
from .wires import SPACING, Tube

# In quads, how wide a quad stands round a tube, and how many there are at least and at most.
_COLUMN, _FEWEST_COLUMNS, _MOST_COLUMNS = 0.6, 6, 12
# In quads from ring to ring where a tube is straight: usually, and on one that is not longer than
# so many radii.
_RING, _SHORT_RING, _SHORT = 1.25, 0.8, 8.0
# In radii, how deep an end goes under the skin of the body.
_DEEP = 0.8
# In places of the line, the least that is worth a tube.
_FEWEST_PLACES = 9
# The last rings of a round tip, narrower one after the other.
_TIP = numpy.array([0.97, 0.85, 0.62])


class _Try(NamedTuple):
    # Over how many places the line is smoothed, how much it may turn from ring to ring (radians),
    # how thick the tube is, and in radii how much earlier both ends stop: a loop whose two ends
    # meet in the body has no room for them.
    smooth: float
    turn: float
    thick: float
    shorter: float


# One after the other, until nothing crosses or folds: the line is eased, the rings stand wider, at
# last the tube is thinner.
_TRIES = (
    _Try(3, 0.5, 1, 0),
    _Try(3, 0.9, 1, 0),
    _Try(6, 0.9, 1, 0),
    _Try(3, 0.9, 1, 0.7),
    _Try(3, 0.9, 1, 1.5),
    _Try(3, 0.9, 1, 2.5),
    _Try(3, 0.9, 0.92, 3.5),
    _Try(6, 0.9, 0.92, 2.5),
    _Try(10, 1.2, 0.92, 0),
    _Try(14, 1.4, 0.8, 2.5),
)


@dataclass(frozen=True)
class LaidTube:
    # Its points: ring by ring, then those inside the blocks at both ends.
    mesh: QuadMesh
    rings: int
    columns: int

    def ends(self) -> list[tuple[numpy.ndarray, numpy.ndarray]]:
        # For each end, the points of its last ring and the block, and those of the ring before it.
        ringed = self.rings * self.columns
        numbers = numpy.arange(ringed).reshape(self.rings, self.columns)
        first, last = numpy.split(numpy.arange(ringed, len(self.mesh.points)), 2)
        return [
            (numpy.append(numbers[0], first), numbers[1]),
            (numpy.append(numbers[-1], last), numbers[-2]),
        ]


@dataclass(frozen=True)
class _Line:
    # By place: where the middle is and the oval round it.
    points: numpy.ndarray
    ovals: numpy.ndarray

    def turned(self) -> Self:
        return type(self)(self.points[::-1], self.ovals[::-1])

    def followed(self, by: Self) -> Self:
        return type(self)(
            numpy.concatenate((self.points, by.points)), numpy.concatenate((self.ovals, by.ovals))
        )


def laid_tubes(
    points: numpy.ndarray, triangles: numpy.ndarray, tubes: Sequence[Tube], quad: float
) -> list[LaidTube]:
    # points, triangles: the shape without its tubes. One that lies inside it is not laid.
    body = triangle_tree(points, triangles)
    laid = [_best_of(tube, body, quad) for tube in tubes]
    return [tube for tube in laid if tube is not None]


def faults_of(mesh: QuadMesh) -> int:
    # What folds and what goes through itself.
    return int(folded_vertices(mesh.points, mesh.quads).sum()) + len(crossing_quads(mesh))


def _best_of(tube: Tube, body: Walls, quad: float) -> LaidTube | None:
    # The first one without a fault, or the one with the fewest.
    best, least = None, numpy.inf
    for each in _TRIES:
        line = _line_outside(tube, body, each)
        if line is None:
            break
        laid = _laid(tube, line, body, each, quad)
        wrong = faults_of(laid.mesh)
        if wrong < least:
            best, least = laid, wrong
        if not wrong:
            break
    return best


def _depths(body: Walls, places: numpy.ndarray) -> numpy.ndarray:
    # How far under the skin of the body each place is; below zero outside.
    found, ways, _, _ = body.nearest(places)
    return dots(found - places.astype(numpy.float32), ways)


def _line_outside(tube: Tube, body: Walls, each: _Try) -> slice | None:
    # Which places of the line are laid: up to a little under the skin of the body.
    outside = _depths(body, tube.points) < 0
    if not outside.any():
        return None
    step, last = SPACING * tube.ball, len(outside) - 1
    deep, shorter = int(_DEEP * tube.radius / step), int(each.shorter * tube.radius / step)
    first = 0 if tube.tips[0] is not None else max(0, outside.argmax() - deep)
    if tube.tips[1] is None:
        last = min(last, last - outside[::-1].argmax() + deep)
    kept = slice(first + shorter, last - shorter + 1)
    return kept if kept.stop - kept.start >= _FEWEST_PLACES else None


def _laid(tube: Tube, kept: slice, body: Walls, each: _Try, quad: float) -> LaidTube:
    points, first = tube.points[kept], tube.first[kept]
    eased = each.smooth > _TRIES[0].smooth
    if eased:
        inner = smoothed(points, each.smooth)[1:-1]
        points = numpy.concatenate((points[:1], inner, points[-1:]))
    line = _Line(points, tube.ovals[kept] * each.thick)
    ends = [
        _tip_added(ahead, tip, tube.radius)
        if tip is not None
        else _led_into(ahead, body, tube, quad)
        if not each.shorter
        else None
        for ahead, tip in zip((line.turned(), line), tube.tips, strict=True)
    ]
    before, after = ends
    if before is not None:
        line = line.turned().followed(before).turned()
    if after is not None:
        line = line.followed(after)
    if any(end is not None and tip is None for end, tip in zip(ends, tube.tips, strict=True)):
        line = replace(line, points=smoothed(line.points, each.smooth))
    if eased or before is not None or after is not None:
        # The ways across the line that was found do not fit this one.
        ways = ways_ahead(line.points)
        first = carried(ways, across(ways[0]))
    if before is not None or after is not None:
        line = replace(line, ovals=line.ovals * [1, 0, 0])
    return _ringed(line, first, tube.radius, each.turn, quad)


def _tip_added(line: _Line, tip: numpy.ndarray, radius: float) -> _Line:
    way = tip - line.points[-1]
    way = way * max(0, 1 - 0.35 * radius / (numpy.linalg.norm(way) + 1e-12))
    points = line.points[-1] + way * numpy.linspace(0, 1, len(_TIP) + 1)[1:, None]
    return _Line(points, line.ovals[-1] * _TIP[:, None])


def _led_into(line: _Line, body: Walls, tube: Tube, quad: float) -> _Line | None:
    # From an end that stopped short of the body: along its own way, or else to the nearest wall.
    end = line.points[-1]
    if _depths(body, end[None])[0] > 0:
        return None
    way = end - line.points[-5]
    way /= numpy.linalg.norm(way) + 1e-30
    ahead = way.astype(numpy.float32)
    place, facing, _, _ = body.ray_cast(end.tolist(), way.tolist(), 3 * quad)
    if place is None or facing.dot(way.tolist()) >= 0:
        places, ways, _, _ = body.nearest(end[None])
        place, ahead = places[0], -ways[0]
    goal = numpy.array(place, dtype=numpy.float32) + ahead * _DEEP * float(tube.radius)
    way = goal.astype(float) - end
    count = max(2, int(numpy.linalg.norm(way) / (SPACING * tube.ball)))
    points = end + way * numpy.linspace(0, 1, count + 1)[1:, None]
    return _Line(points, numpy.repeat(line.ovals[-1:], count, axis=0))


def _ringed(line: _Line, first: numpy.ndarray, radius: float, turn: float, quad: float) -> QuadMesh:
    # first: by place of the line a way across it. radius: the usual one.
    lengths, ways = lengths_along(line.points), ways_ahead(line.points)
    wide = _RING if lengths[-1] > _SHORT * radius else _SHORT_RING
    at = ring_places(line.points, wide * quad, turn)
    middles, ways, first, ovals = (
        placed(at, lengths, values) for values in (line.points, ways, first, line.ovals)
    )
    ways /= numpy.linalg.norm(ways, axis=1)[:, None]
    first -= ways * (first * ways).sum(axis=1)[:, None]
    first /= numpy.linalg.norm(first, axis=1)[:, None]
    second = numpy.cross(ways, first)
    columns = 2 * round(2 * numpy.pi * radius / (_COLUMN * quad) / 2)
    columns = min(max(columns, _FEWEST_COLUMNS), _MOST_COLUMNS)
    angles = numpy.arange(columns) * 2 * numpy.pi / columns
    mean, cosine, sine = numpy.split(ovals, 3, axis=1)
    away = mean + cosine * numpy.cos(2 * angles) + sine * numpy.sin(2 * angles)
    outwards = (
        numpy.cos(angles)[:, None] * first[:, None] + numpy.sin(angles)[:, None] * second[:, None]
    )
    return _closed(middles[:, None] + away[..., None] * outwards)


def _closed(rings: numpy.ndarray) -> LaidTube:
    # rings: the places by ring and column. Quads between them, and a block of quads at each end.
    count, columns = rings.shape[:2]
    numbers = numpy.arange(count * columns).reshape(count, columns)
    beside = numpy.roll(numbers, -1, axis=1)
    sides = numpy.stack((numbers[:-1], beside[:-1], beside[1:], numbers[1:]), axis=2)
    points, first = _capped(numbers[0], rings[0], numbers.size)
    more, last = _capped(numbers[-1], rings[-1], numbers.size + len(points))
    points = numpy.concatenate((rings.reshape(-1, 3), points, more))
    quads = numpy.concatenate((sides.reshape(-1, 4), first, last[:, ::-1]))
    return LaidTube(QuadMesh(points, quads), count, columns)


def _block(columns: int) -> tuple[int, int]:
    # How many quads wide and high the block is that closes a ring.
    wide = max(1, columns // 4)
    return wide, columns // 2 - wide


def _capped(
    ring: numpy.ndarray, places: numpy.ndarray, free: int
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # A block of quads over a ring with an even number of points: its inner points, numbered from
    # `free` on, and the quads.
    wide, high = _block(len(ring))
    columns, rows = rim_of_block(high, wide)
    numbers = numpy.zeros((wide + 1, high + 1), dtype=int)
    block = numpy.zeros((*numbers.shape, 3))
    numbers[rows, columns], block[rows, columns] = ring, places
    u, v = (numpy.arange(1, size) / size for size in (wide, high))
    u, v = u[:, None, None], v[None, :, None]
    between = (1 - v) * block[1:-1, :1] + v * block[1:-1, -1:]
    between = (between + (1 - u) * block[:1, 1:-1] + u * block[-1:, 1:-1]) / 2
    inner = numbers[1:-1, 1:-1]
    inner[:] = free + numpy.arange(inner.size).reshape(inner.shape)
    return between.reshape(-1, 3), quads_between(numbers)
