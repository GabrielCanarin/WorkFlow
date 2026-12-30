# Tunnels that are too thin for the quads: the shortest loops that do not split the mesh are found,
# the wall there is taken out, and both ends are capped.
from collections import deque
from collections.abc import Iterator

import numpy

from ...services.surface_grid import Grid
from ...services.surface_topology import quad_vertex_normals
from ..quad_mesh import QuadMesh, torn_edges
from .extra_row import (
    Side,
    both_ways,
    quads_beside,
    renamed,
    sides_of,
    way_across,
    with_row,
)
from .ring_grid import ring_grid

_MOST_TUNNELS = 20
_LONGEST_LOOP = 13
# In quads.
_WIDEST_LOOP = 10
# The mean cosine between the way in from the loop and the normal there: below it the loop goes
# round something solid.
_LEAST_OPEN = 0.35
# The mouth is where the ring gets wider than so many times the loop and some quads.
_MOUTH = 1.7
_MOUTH_MORE = 2
_MOUTH_EDGES = 16
_DEEPEST = 12


def without_tunnels(
    mesh: QuadMesh, inside: numpy.ndarray, quad: float
) -> tuple[QuadMesh, list[numpy.ndarray]]:
    # Only tunnels whose vertices are `inside`. Also the corners of the walls that were taken out.
    gone: list[numpy.ndarray] = []
    inside = inside.copy()
    while len(gone) < _MOST_TUNNELS:
        closed = _first_closed(mesh, inside, quad)
        if closed is None:
            break
        mesh, wall = closed
        gone.append(wall)
        inside = numpy.append(inside, numpy.ones(len(mesh.points) - len(inside), dtype=bool))
    return mesh, gone


def _first_closed(
    mesh: QuadMesh, inside: numpy.ndarray, quad: float
) -> tuple[QuadMesh, numpy.ndarray] | None:
    # A loop that cannot be closed bars its vertices from the others.
    for loop in _thinnest_first(mesh, inside, quad):
        if not inside[loop].all():
            continue
        closed = _closed(mesh, inside, loop, quad)
        if closed is not None:
            return closed
        inside[loop] = False
    return None


def _thinnest_first(mesh: QuadMesh, inside: numpy.ndarray, quad: float) -> list[list[int]]:
    normals = quad_vertex_normals(mesh.points, mesh.quads)
    loops: list[list[int]] = []
    costs: list[float] = []
    for loop in _loops(Grid.of(mesh.quads, len(mesh.points)), inside):
        if not inside[loop].all() or len(loop) < 3:
            continue
        around = _around(mesh.points, loop) / quad
        inwards = mesh.points[loop].mean(axis=0) - mesh.points[loop]
        inwards /= numpy.linalg.norm(inwards, axis=1)[:, None] + 1e-12
        openness = (inwards * normals[loop]).sum(axis=1).mean()
        if openness < _LEAST_OPEN or around > _WIDEST_LOOP:
            continue
        loops.append(loop)
        costs.append((len(loop) + around) * (1.4 - openness))
    return [loops[at] for at in numpy.argsort(costs, kind="stable")]


def _around(points: numpy.ndarray, ring: list[int]) -> float:
    places = points[ring]
    return float(numpy.linalg.norm(numpy.roll(places, -1, axis=0) - places, axis=1).sum())


def _loops(grid: Grid, inside: numpy.ndarray) -> Iterator[list[int]]:
    # From each vertex inside, the loops that close where two shortest ways meet and that go round a
    # handle. None that runs along an open border.
    marks = _handle_marks(grid)
    if not any(marks):
        return
    beside = _edges_beside(grid)
    for start in numpy.flatnonzero(inside).tolist():
        found = {start: (0, 0, -1)}
        waiting = deque([start])
        while waiting:
            vertex = waiting.popleft()
            steps, mark, previous = found[vertex]
            if steps > _LONGEST_LOOP // 2:
                break
            for other, edge in beside[vertex]:
                if other == previous:
                    continue
                crossed = mark ^ marks[edge]
                if other not in found:
                    found[other] = (steps + 1, crossed, vertex)
                    waiting.append(other)
                elif found[other][1] ^ crossed and steps + found[other][0] < _LONGEST_LOOP:
                    loop = [*_way_back(found, vertex)[::-1], *_way_back(found, other)[:-1]]
                    if len(set(loop)) == len(loop) and not grid.border[loop].any():
                        yield loop


def _way_back(found: dict[int, tuple[int, int, int]], vertex: int) -> list[int]:
    way = [vertex]
    while found[way[-1]][2] >= 0:
        way.append(found[way[-1]][2])
    return way


def _edges_beside(grid: Grid) -> list[list[tuple[int, int]]]:
    beside: list[list[tuple[int, int]]] = [[] for _ in grid.valence]
    for edge, (one, other) in enumerate(grid.pairs.tolist()):
        beside[one].append((other, edge))
        beside[other].append((one, edge))
    return beside


def _handle_marks(grid: Grid) -> list[int]:
    # A number of bits for each edge: along a loop their sum without carrying is nothing unless it
    # goes round a handle. The edges in no tree, neither of the vertices nor of the quads, are the
    # handles, two for each.
    tree = _vertex_tree(grid)
    quads_at: list[list[int]] = [[] for _ in grid.pairs]
    for number, edges in enumerate(grid.edge.tolist()):
        for edge in edges:
            quads_at[edge].append(number)
    above, depth, crossed = _quad_tree(grid, tree, quads_at)
    handles = [
        edge
        for edge in range(len(grid.pairs))
        if not tree[edge] and edge not in crossed and len(quads_at[edge]) == 2
    ]
    marks = [0] * len(grid.pairs)
    for bit, edge in enumerate(handles):
        marks[edge] ^= 1 << bit
        one, other = quads_at[edge]
        while one != other:
            if depth[one] < depth[other]:
                one, other = other, one
            one, over = above[one]
            marks[over] ^= 1 << bit
    return marks


def _vertex_tree(grid: Grid) -> list[bool]:
    beside, chosen = _edges_beside(grid), [False] * len(grid.pairs)
    seen = [not own for own in beside]
    for root in range(len(beside)):
        if seen[root]:
            continue
        seen[root] = True
        waiting = deque([root])
        while waiting:
            for other, edge in beside[waiting.popleft()]:
                if not seen[other]:
                    seen[other] = chosen[edge] = True
                    waiting.append(other)
    return chosen


def _quad_tree(
    grid: Grid, held: list[bool], quads_at: list[list[int]]
) -> tuple[dict[int, tuple[int, int]], dict[int, int], set[int]]:
    # Over the edges that the tree of the vertices leaves: for each quad the one above it and the
    # edge between them, how deep it is, and the edges in use.
    edges = grid.edge.tolist()
    above: dict[int, tuple[int, int]] = {}
    depth: dict[int, int] = {}
    crossed: set[int] = set()
    for root in range(len(edges)):
        if root in depth:
            continue
        depth[root] = 0
        waiting = deque([root])
        while waiting:
            quad = waiting.popleft()
            for edge in edges[quad]:
                if held[edge] or len(quads_at[edge]) != 2:
                    continue
                other = sum(quads_at[edge]) - quad
                if other not in depth:
                    above[other], depth[other] = (quad, edge), depth[quad] + 1
                    crossed.add(edge)
                    waiting.append(other)
    return above, depth, crossed


def _closed(
    mesh: QuadMesh, inside: numpy.ndarray, loop: list[int], quad: float
) -> tuple[QuadMesh, numpy.ndarray] | None:
    # The mesh without the tunnel, and its wall. None when the ends cannot be capped.
    sides = sides_of(mesh.quads)
    wall, mouth = _opened(mesh, sides, inside, loop, quad)
    behind, other_mouth = _opened(mesh, sides, inside, loop[::-1], quad)
    if wall & behind or set(mouth) & set(other_mouth):
        behind, other_mouth = set(), loop[::-1]
    taken = sorted(wall | behind)
    rest = QuadMesh(mesh.points, numpy.delete(mesh.quads, taken, axis=0))
    if set(mouth) & set(other_mouth):
        rest, other_mouth = _parted(rest, loop, other_mouth)
    if len(mouth) % 2:
        within = numpy.append(inside, numpy.ones(len(rest.points) - len(inside), dtype=bool))
        way = way_across(rest, mouth, other_mouth, within)
        row = None if way is None else with_row(rest, way)
        if row is None:
            return None
        rest = row[0]
    capped = _capped(rest, {(other, one) for one, other in sides} - set(sides), quad)
    if capped is None or torn_edges(capped) > torn_edges(mesh):
        return None
    return capped, mesh.points[mesh.quads[taken]]


def _opened(
    mesh: QuadMesh, sides: dict[Side, int], inside: numpy.ndarray, loop: list[int], quad: float
) -> tuple[set[int], list[int]]:
    # From the loop to one side, ring by ring, until the tunnel opens: the quads of the wall, and
    # the last ring.
    start = both_ways(loop, closed=True)
    widest = _MOUTH * _around(mesh.points, loop) + _MOUTH_MORE * quad
    wall, mouth = set(), loop
    front = {sides[side] for side in zip(loop, [*loop[1:], loop[0]], strict=True)}
    for _ in range(_DEEPEST):
        line = both_ways(mouth, closed=True)
        more = wall | set(quads_beside(mesh.quads, sides, front, line))
        ring = _ring_round(mesh.quads, sides, more, start)
        if ring is None or set(ring) & set(loop) or not inside[ring].all():
            break
        if _around(mesh.points, ring) > widest or len(ring) > _MOUTH_EDGES:
            break
        wall, mouth = more, ring
        front = {sides[side] for side in zip(ring, [*ring[1:], ring[0]], strict=True)}
    return wall, mouth


def _ring_round(
    quads: numpy.ndarray, sides: dict[Side, int], chosen: set[int], start: set[Side]
) -> list[int] | None:
    # Round the chosen quads on the far side of where they start, as the quads beyond run. None when
    # it is not one ring or an open border is part of it.
    after: dict[int, int] = {}
    for number in sorted(chosen):
        quad = quads[number].tolist()
        for one, other in zip(quad, (*quad[1:], quad[0]), strict=True):
            beyond = sides.get((other, one))
            if beyond in chosen or (one, other) in start:
                continue
            if beyond is None or other in after:
                return None
            after[other] = one
    return _whole_ring(after)


def _whole_ring(after: dict[int, int]) -> list[int] | None:
    if not after:
        return None
    ring = [next(iter(after))]
    while (following := after.get(ring[-1])) != ring[0]:
        if following is None or len(ring) > len(after):
            return None
        ring.append(following)
    return ring if len(ring) == len(after) else None


def _parted(mesh: QuadMesh, loop: list[int], mouth: list[int]) -> tuple[QuadMesh, list[int]]:
    # Both ends are the loop itself: one of them takes copies of its vertices.
    names = {vertex: len(mesh.points) + at for at, vertex in enumerate(loop)}
    sides, quads = sides_of(mesh.quads), mesh.quads.copy()
    first = [sides[side] for side in zip(mouth, [*mouth[1:], mouth[0]], strict=True)]
    beside = quads_beside(quads, sides, first, both_ways(loop, closed=True))
    quads[beside] = renamed(quads[beside], names)
    points = numpy.concatenate((mesh.points, mesh.points[loop]))
    return QuadMesh(points, quads), [names[vertex] for vertex in mouth]


def _capped(mesh: QuadMesh, own: set[Side], quad: float) -> QuadMesh | None:
    # `own`: the open sides the mesh had before, which stay open.
    sides = sides_of(mesh.quads)
    after: dict[int, int] = {}
    for one, other in sides:
        if (other, one) in sides or (other, one) in own:
            continue
        if other in after:
            return None
        after[other] = one
    points, quads = mesh.points, [mesh.quads]
    while after:
        ring = [next(iter(after))]
        while (following := after.pop(ring[-1], None)) != ring[0]:
            if following is None:
                return None
            ring.append(following)
        grid = ring_grid(points[ring], quad) if len(ring) % 2 == 0 else None
        if grid is None:
            return None
        quads.append(grid.named(ring, len(points)))
        points = numpy.concatenate((points, grid.inside))
    return QuadMesh(points, numpy.concatenate(quads))
