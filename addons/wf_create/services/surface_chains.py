# Turns lines that cross a surface anywhere into chains of its edges, by moving the vertices they
# pass closest to. Lengths are in edges of the surface unless the name says otherwise.
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise

import numpy
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from .polylines import Line, point_tree, resampled
from .surface_paths import Roads, cheapest_path
from .surface_topology import (
    Surface,
    grown,
    neighbour_lists,
    neighbour_mean,
)

_DETAIL = 6
_STRIDE = 3.0
_VISITS = 600
# Vertices far from the line, or already in another chain, are a detour.
_AWAY_COST, _TAKEN_COST = 4.0, 60.0
_EVEN_ROUNDS = 40
_MIN_RING, _MIN_CHAIN = 6, 4
# The surface around a chain gives way over this many edges and rounds.
_ROOM, _ROOM_ROUNDS = 3, 12
# Laying it back on the surface takes most of the time and is not needed in every round.
_LAID_BACK_EVERY = 3
# A triangle pulled over a right-angled corner turns this much without being upside down. One pulled
# over the end of a thin wall turns more, but then it goes on like the ones beside it.
_TURNED, _SLIVER = -0.25, 0.01
_LOOSENINGS = 6


@dataclass(frozen=True)
class _Chain:
    vertices: list[int]
    places: numpy.ndarray
    closed: bool

    def edges(self) -> list[tuple[int, int]]:
        following = self.vertices[1:] + (self.vertices[:1] if self.closed else [])
        return [(min(pair), max(pair)) for pair in zip(self.vertices, following, strict=False)]


class _Costs(dict[int, float]):
    def __init__(self, cost: Callable[[int], float]) -> None:
        super().__init__()
        self._cost = cost

    def __missing__(self, vertex: int) -> float:
        self[vertex] = value = self._cost(vertex)
        return value


def lay_lines(
    surface: Surface, lines: list[Line], unbroken: range = range(0)
) -> tuple[Surface, numpy.ndarray]:
    # The surface with its vertices moved and the pairs of them that are now edges along the lines.
    # Where there is no room to be exactly on a line, its vertices stay near it and nothing is
    # held there: edges that zigzag around the line would scatter irregular vertices along it. The
    # lines numbered in `unbroken` are held there too: the end of a wall must not be lost.
    chains, whole = _chains(surface, lines, unbroken)
    pairs = sorted({pair for chain in chains for pair in chain.edges()})
    hard = numpy.array(pairs, dtype=numpy.int64).reshape(-1, 2)
    fine = ~_slivers(surface)
    tree = surface.tree()
    count = len(surface.points)
    pinned, movable = numpy.ones(count, dtype=bool), numpy.ones(count, dtype=bool)
    for attempt in range(_LOOSENINGS):
        moved = surface.moved(_with_room(surface, chains, pinned, movable, tree))
        spoiled = _spoiled(moved, surface, hard) & fine
        if not spoiled.any():
            break
        crowded = numpy.zeros(count, dtype=bool)
        crowded[surface.triangles[spoiled]] = True
        crowded = grown(crowded, surface.edges.pairs, attempt)
        pinned &= ~crowded
        # A surface too crumpled to give way is left alone there.
        if attempt >= _LOOSENINGS // 2:
            movable &= ~crowded
    # Whatever is still spoiled goes back to where it was, and there no line is held.
    back = numpy.zeros(count, dtype=bool)
    while spoiled.any():
        back[surface.triangles[spoiled]] = True
        moved = surface.moved(numpy.where(back[:, None], surface.points, moved.points))
        spoiled = _spoiled(moved, surface, hard) & fine
    pinned = pinned & ~back | whole
    return moved, hard[pinned[hard].all(axis=1)]


def _spoiled(moved: Surface, surface: Surface, hard: numpy.ndarray) -> numpy.ndarray:
    edges, normals, count = surface.edges, moved.normals, len(surface.points)
    turned = (normals * surface.normals).sum(axis=1) < _TURNED
    bent = (normals[edges.left] * normals[edges.right]).sum(axis=1) < _TURNED
    held = numpy.isin(edges.pairs @ (count, 1), hard @ (count, 1))
    folded = numpy.zeros(len(normals), dtype=bool)
    for faces in (edges.left, edges.right):
        folded[faces[bent & ~held]] = True
    return turned & folded | _slivers(moved)


def _slivers(surface: Surface) -> numpy.ndarray:
    corners = surface.points[surface.triangles]
    sides = ((corners - numpy.roll(corners, -1, axis=1)) ** 2).sum(axis=2)
    return 2 * surface.areas < _SLIVER * sides.max(axis=1)


def _with_room(
    surface: Surface,
    chains: list[_Chain],
    pinned: numpy.ndarray,
    movable: numpy.ndarray,
    tree: BVHTree,
) -> numpy.ndarray:
    points, edges = surface.points, surface.edges
    targets: dict[int, numpy.ndarray] = {}
    for chain in chains:
        for vertex, place in zip(chain.vertices, chain.places, strict=True):
            if pinned[vertex]:
                targets.setdefault(vertex, place)
    if not targets:
        return points
    fixed = numpy.array(list(targets))
    goal, start = numpy.array(list(targets.values())), points[fixed]
    around = numpy.zeros(len(points), dtype=bool)
    around[[vertex for chain in chains for vertex in chain.vertices]] = True
    around = grown(around, edges.pairs, _ROOM)
    pairs = edges.pairs[around[edges.pairs].any(axis=1)]
    around[fixed] = around[edges.border] = False
    around &= movable
    moved, nothing = points.copy(), 1e-5 * float(numpy.ptp(points, axis=0).max())
    laid = moved[around]
    for step in range(1, _ROOM_ROUNDS + 1):
        share = min(1.0, 2 * step / _ROOM_ROUNDS)
        moved[fixed] = start + share * (goal - start)
        moved[around] = 0.5 * (moved[around] + neighbour_mean(moved, pairs)[around])
        if step % _LAID_BACK_EVERY:
            continue
        # They were on the surface, so it is never farther than they went.
        reach = 1.01 * numpy.linalg.norm(moved[around] - laid, axis=1) + nothing
        nearest = map(tree.find_nearest, moved[around].tolist(), reach.tolist())
        laid = numpy.array([hit[0] for hit in nearest]).reshape(-1, 3)
        moved[around] = laid
    return moved


def _chains(
    surface: Surface, lines: list[Line], unbroken: range
) -> tuple[list[_Chain], numpy.ndarray]:
    # And the vertices of the unbroken ones.
    layer, chains = _Layer(surface), []
    whole = numpy.zeros(len(surface.points), dtype=bool)
    for number, line in enumerate(lines):
        chain = layer.chain(line)
        if chain is not None:
            chains.append(chain)
            whole[chain.vertices] |= number in unbroken
    return chains, whole


class _Layer:
    def __init__(self, surface: Surface) -> None:
        edges, points = surface.edges, surface.points
        pairs = numpy.concatenate((edges.pairs, edges.border))
        self._vertices = point_tree(points)
        self._places = points.tolist()
        self._roads = Roads(self._places, neighbour_lists(len(points), pairs))
        sides = points[pairs[:, 0]] - points[pairs[:, 1]]
        self._edge = float(numpy.linalg.norm(sides, axis=1).mean())
        self._taken: set[int] = set()

    def chain(self, line: Line) -> _Chain | None:
        fine = resampled(line, self._edge / _DETAIL)
        on_line = point_tree(fine.points)
        walked = self._walk(line, on_line)
        if walked is None:
            return None
        route = _without_detours(walked[:-1] if line.closed else walked)
        if len(route) < (_MIN_RING if line.closed else _MIN_CHAIN):
            return None
        along = numpy.array([on_line.find(self._places[vertex])[1] for vertex in route], float)
        spread = _spread_evenly(along, len(fine.points) - 1, line.closed)
        if spread is None:
            return None
        self._taken.update(route)
        index = numpy.arange(len(fine.points))
        columns = [numpy.interp(spread, index, fine.points[:, axis]) for axis in range(3)]
        return _Chain(route, numpy.stack(columns, axis=1), line.closed)

    def _walk(self, line: Line, on_line: KDTree) -> list[int] | None:
        def cost(vertex: int) -> float:
            away = on_line.find(self._places[vertex])[2] / self._edge
            return 1 + _AWAY_COST * away**2 + (_TAKEN_COST if vertex in self._taken else 0)

        costs = _Costs(cost)
        stops: list[int] = []
        strides = resampled(line, _STRIDE * self._edge).points
        for place in strides[: -1 if line.closed else None].tolist():
            vertex = self._vertices.find(place)[1]
            if not stops or stops[-1] != vertex:
                stops.append(vertex)
        if line.closed:
            stops.append(stops[0])
        walked = stops[:1]
        for start, goal in pairwise(stops):
            path = cheapest_path(self._roads, start, goal, costs, _VISITS)
            if path is None:
                return None
            walked += path[1:]
        return walked


def _without_detours(walked: list[int]) -> list[int]:
    route: list[int] = []
    position: dict[int, int] = {}
    for vertex in walked:
        if vertex in position:
            for skipped in route[position[vertex] + 1 :]:
                del position[skipped]
            route = route[: position[vertex] + 1]
        else:
            position[vertex] = len(route)
            route.append(vertex)
    return route


def _spread_evenly(along: numpy.ndarray, span: int, closed: bool) -> numpy.ndarray | None:
    # Where each vertex goes along the line, in order and with room between them.
    if not closed:
        along = numpy.maximum.accumulate(along)
        for _ in range(_EVEN_ROUNDS):
            along[1:-1] = 0.5 * along[1:-1] + 0.25 * (along[:-2] + along[2:])
        return along
    steps = (numpy.diff(numpy.append(along, along[0])) + span / 2) % span - span / 2
    if abs(steps.sum() - span) > 1:
        return None
    along = along[0] + numpy.concatenate(([0.0], numpy.cumsum(steps[:-1])))
    for _ in range(_EVEN_ROUNDS):
        before = numpy.concatenate(([along[-1] - span], along[:-1]))
        after = numpy.concatenate((along[1:], [along[0] + span]))
        along = 0.5 * along + 0.25 * (before + after)
    return along % span
