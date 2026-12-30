# A cap whose columns run together towards its middle: some of them end on the way, in four quiet
# places each time, so that the quads keep their size.
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from ...services.polylines import point_tree
from ..quad_mesh import QuadMesh, edges_of
from ..vectors import soft_unit
from .band_grid import spanned
from .blocks import block_over
from .even_rings import Parted, even_rings
from .lay import faults_of
from .patched import patched
from .profiles import Part
from .ring_net import Ending, RingNet, apart, ring_net
from .sheet import Sheet

# The fewest edges a ring of a cap has, how many rings there are at least, and how much shorter
# the inmost one is than the first.
_FEWEST_EDGES, _FEWEST_RINGS, _SHORTER = 16, 4, 0.7
# The irregular vertices of a cap: the corners of the block in its middle.
_CORNERS = 4
# In quads: how wide a quad in a ring should be, and how near a line of the shape makes a ring one
# that no column ends on.
_WIDE, _ON_LINE = 1.1, 0.3
# How many rings the middle counts as.
_MIDDLE = 4
# What an ending costs, and more by the square of its columns; how much a first one and any other
# must save.
_COST, _COST_EACH = 1.2, 0.12
_WORTH_FIRST, _WORTH_MORE = 0.5, 4.0
_MOST_ENDINGS, _FEWEST_LEFT = 8, 12
# How much a vertex goes by those on the next ring.
_ALONG = 0.5
_BLOCK_ROUNDS = 400
# In quads, how far a vertex goes to the surface.
_REACH = 0.6
_MOST_CAPS = 12


class _Cap(NamedTuple):
    # Its rings from the outside in, each from the vertex on that lies on the first column, and
    # the quads: those inside the last ring first, then ring by ring outwards.
    rings: numpy.ndarray
    quads: list[numpy.ndarray]


def with_calm_caps(part: Part, mesh: QuadMesh) -> QuadMesh:
    faults, tried = faults_of(mesh), set()
    for _ in range(_MOST_CAPS):
        calmer = _with_calm_cap(part, Sheet(mesh), tried)
        if calmer is None:
            break
        if faults_of(calmer) <= faults:
            mesh = calmer
    return mesh


def _with_calm_cap(part: Part, sheet: Sheet, tried: set[tuple[float, ...]]) -> QuadMesh | None:
    # tried: the places of the caps that were looked at.
    for cap in _caps(sheet):
        places = sheet.mesh.points[cap.rings]
        middle = tuple(places[-1].mean(axis=0).round(4).tolist())
        if middle in tried:
            continue
        tried.add(middle)
        endings = _endings(places, part)
        net = ring_net(places.shape[1], len(places) - 1, endings) if endings else None
        if net is None:
            continue
        points, quads = _laid(cap, sheet.mesh, net, endings, part)
        after = patched(sheet, numpy.concatenate(cap.quads), points, quads)
        if after is not None:
            return after.mesh
    return None


def _caps(sheet: Sheet) -> Iterator[_Cap]:
    rings = [ring for ring in even_rings(sheet) if len(ring) >= _FEWEST_EDGES]
    parted = Parted(sheet, [ring for ring in rings if len(ring) % 2 == 0])
    for number, patch in enumerate(parted.patches):
        corners = parted.irregular(patch)
        if len(patch.rings) != 1 or len(corners) != _CORNERS or (corners != 3).any():
            continue
        if parted.holes(patch) == 0:
            cap = _cap_round(parted, number)
            if len(cap.rings) > _FEWEST_RINGS:
                yield cap


def _cap_round(parted: Parted, number: int) -> _Cap:
    # The rings of equally many quads round the block, as far out as they go.
    patch = parted.patches[number]
    (ring,) = patch.rings
    rings, quads = [parted.rings[ring]], [patch.quads]
    while beyond := [other for other in parted.patches_at[ring] if other != number]:
        number = beyond[0]
        patch = parted.patches[number]
        if len(patch.rings) != 2 or len(patch.quads) != len(rings[-1]):
            break
        (ring,) = patch.rings - {ring}
        if len(parted.rings[ring]) != len(rings[-1]):
            break
        rings.append(parted.rings[ring])
        quads.append(patch.quads)
    return _Cap(_by_column(parted.sheet, rings[::-1]), quads)


def _by_column(sheet: Sheet, rings: Sequence[Sequence[int]]) -> numpy.ndarray:
    pairs = sheet.grid.pairs
    start, end = numpy.concatenate((pairs, pairs[:, ::-1])).T
    ordered = [numpy.array(rings[0])]
    for ring in rings[1:]:
        inwards = numpy.isin(start, ordered[-1]) & numpy.isin(end, ring)
        following = numpy.empty(len(sheet.mesh.points), dtype=int)
        following[start[inwards]] = end[inwards]
        ordered.append(following[ordered[-1]])
    return numpy.array(ordered)


def _endings(places: numpy.ndarray, part: Part) -> list[Ending]:
    # places: of the vertices by ring and column.
    rings, count = places.shape[:2]
    sides = numpy.linalg.norm(numpy.roll(places, -1, axis=1) - places, axis=2)
    around = sides.mean(axis=1) * count
    if around[-1] > _SHORTER * around[0]:
        return []
    plan = _Columns(around / (_WIDE * part.quad), _on_line(places, part))
    columns, endings, start = numpy.full(rings, count), [], 1
    now = plan.cost(columns)
    while len(endings) < _MOST_ENDINGS:
        found = plan.next_ending(columns, start)
        if found is None or found.cost > now - (_WORTH_MORE if endings else _WORTH_FIRST):
            break
        # The second four lie between the first ones.
        first = 0.125 if endings else 0
        endings += [
            Ending(found.ring, (at + 0.5) / _CORNERS + first, found.pairs) for at in range(_CORNERS)
        ]
        now, columns, start = found.cost, found.columns, found.ring + found.pairs + 1
    return endings


def _on_line(places: numpy.ndarray, part: Part) -> numpy.ndarray:
    # Whether each ring lies on a line of the shape.
    if not part.guides:
        return numpy.zeros(len(places), dtype=bool)
    lines = point_tree(numpy.concatenate([line.points for line in part.guides]))
    _, away = lines.nearest(places.reshape(-1, 3))
    return numpy.median(away.reshape(places.shape[:2]), axis=1) < _ON_LINE * part.quad


class _Choice(NamedTuple):
    cost: float
    ring: int
    pairs: int
    # Of each ring from then on.
    columns: numpy.ndarray


@dataclass(frozen=True)
class _Columns:
    # By ring: how many columns would give quads of the usual width, and whether it lies on a line.
    fitting: numpy.ndarray
    on_line: numpy.ndarray

    def cost(self, columns: numpy.ndarray) -> float:
        weights = numpy.ones(len(columns))
        weights[-1] = _MIDDLE
        return (weights * numpy.abs(numpy.log(self.fitting / columns))).sum()

    def next_ending(self, columns: numpy.ndarray, start: int) -> _Choice | None:
        # The one that costs least of all from ring `start` on.
        last, choices = len(columns) - 1, []
        for ring in range(start, last - 1):
            for pairs in range(1, last - ring):
                left = columns[ring] - 2 * _CORNERS * pairs
                crowded = 2 * pairs + 1 >= columns[ring] // _CORNERS
                if left < _FEWEST_LEFT or crowded or self.on_line[ring + 1 : ring + pairs].any():
                    continue
                after = columns.copy()
                after[ring + 1 :] = left
                ending = columns[ring] - 2 * _CORNERS * numpy.arange(1, pairs)
                after[ring + 1 : ring + pairs] = ending
                cost = self.cost(after) + _COST + _COST_EACH * pairs * pairs
                choices.append(_Choice(cost, ring, pairs, after))
        return min(choices, key=lambda choice: choice.cost, default=None)


def _laid(
    cap: _Cap, mesh: QuadMesh, net: RingNet, endings: Sequence[Ending], part: Part
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The points of the mesh with the new ones behind them, and the new quads.
    count = cap.rings.shape[1]
    net = net.evened(numpy.arange(len(net.turns)) < count, _ALONG)
    old = mesh.points[cap.rings]
    turns = net.turns % 1
    rim = _rolled_to(net.last, turns, endings[-_CORNERS:])
    block, inner = block_over(rim, len(turns))
    points = _between(old, net.rings, turns)
    points = numpy.concatenate((points, numpy.repeat(points[rim].mean(axis=0)[None], inner, 0)))
    quads = numpy.concatenate((net.quads, block))
    in_block = numpy.arange(len(points)) >= len(turns)
    points = spanned(points, edges_of(quads), in_block, _BLOCK_ROUNDS)
    middle = QuadMesh(mesh.points, mesh.quads[numpy.concatenate(cap.quads[:2])])
    points[in_block] = _onto_middle(points[in_block], old[-1], middle)
    points[count:] = [_on_surface(point, part) for point in points[count:]]
    numbers = len(mesh.points) - count + numpy.arange(len(points))
    numbers[:count] = cap.rings[0]
    return numpy.concatenate((mesh.points, points[count:])), numbers[quads]


def _rolled_to(rim: list[int], turns: numpy.ndarray, endings: Sequence[Ending]) -> list[int]:
    # The last ring from the vertex on that puts the corners of the block where columns ended.
    rows = len(rim) // 4
    columns = len(rim) // 2 - rows
    corners = 0, columns, columns + rows, 2 * columns + rows

    def off(first: int) -> float:
        return sum(
            min(abs(apart(turns[rim[(first + corner) % len(rim)]], each.turn)) for each in endings)
            for corner in corners
        )

    first = min(range(len(rim)), key=off)
    return rim[first:] + rim[:first]


def _between(places: numpy.ndarray, rings: numpy.ndarray, turns: numpy.ndarray) -> numpy.ndarray:
    # Points of the old cap, by ring and by turn.
    last, count = len(places) - 1, places.shape[1]
    ring = numpy.minimum(rings.astype(int), last - 1)
    below = (rings - ring)[:, None]
    column = (turns * count).astype(int) % count
    beside = (turns * count - numpy.floor(turns * count))[:, None]
    outer, inner = (
        places[each, column] * (1 - beside) + places[each, (column + 1) % count] * beside
        for each in (ring, ring + 1)
    )
    return outer * (1 - below) + inner * below


def _onto_middle(points: numpy.ndarray, ring: numpy.ndarray, middle: QuadMesh) -> numpy.ndarray:
    # Along the way the cap looks onto its old middle. ring: the places of the last old ring.
    skin = BVHTree.FromPolygons(middle.points.tolist(), middle.quads.tolist())
    out = ring - ring.mean(axis=0)
    way = Vector(
        soft_unit(numpy.cross(out, numpy.roll(ring, -1, axis=0) - ring.mean(axis=0)).sum(0))
    )
    laid = points.copy()
    for number, point in enumerate(points):
        hits = [skin.ray_cast(Vector(point), way * side) for side in (1, -1)]
        hits = [hit for hit in hits if hit[0] is not None]
        if hits:
            laid[number] = min(hits, key=lambda hit: hit[3])[0]
    return laid


def _on_surface(point: numpy.ndarray, part: Part) -> numpy.ndarray:
    place, *_ = part.walls.find_nearest(Vector(point), _REACH * part.quad)
    return point if place is None else numpy.array(place)
