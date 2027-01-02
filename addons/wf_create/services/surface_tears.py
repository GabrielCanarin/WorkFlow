# Closes the tears an AI mesh is full of. A tear smaller than a few quads is a tunnel through the
# surface, and every tunnel forces irregular vertices around it. The shortest loop around each one
# is cut open and both sides are capped, which leaves the shape as it was.
import heapq
from collections.abc import Iterable
from dataclasses import dataclass

import numpy

from .polylines import point_tree
from .surface_topology import cross, half_edges, surface_edges, vertex_sum

_ROUNDS = 12
# Around a rod the same cut would break it in two: only a thread this thin is a mistake.
_THREAD_SHARE = 0.3
# As a share of the longest one, how close an opening runs to the places of one that stays.
_SAME_OPENING = 0.0125
# As a share of the size of a line, how close to it a vertex is that lies on it.
_ON_LINE = 1e-4
_NEVER = 1e9


@dataclass(frozen=True)
class _Loop:
    length: float
    # Which tunnels it goes around, as bits: two loops with the same ones close the same tear.
    tunnels: int
    vertices: list[int]


@dataclass(frozen=True)
class _Graph:
    ends: numpy.ndarray
    tunnels: list[int]
    # The ways out of each vertex: where to, how long and which tunnels they cross.
    around: list[list[tuple[int, float, int]]]


def close_tears(
    points: numpy.ndarray, triangles: numpy.ndarray, longest: float, spacing: float
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # On a repaired surface. `longest` is the loop around the largest tear, `spacing` the distance
    # between searches.
    if _disagrees(triangles):
        return points, triangles
    changed = None
    for _ in range(_ROUNDS):
        loops, found = _tear_loops(points, triangles, longest, spacing, changed)
        if not loops:
            break
        changed = points[found]
        points, triangles = _cut(points, triangles, loops)
    return points, triangles


def close_openings(
    points: numpy.ndarray,
    triangles: numpy.ndarray,
    longest: float,
    kept: numpy.ndarray | None = None,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # `longest` is how far it is around the largest one. Those that run along the places in `kept`
    # stay.
    if _disagrees(triangles):
        return points, triangles
    small = [loop for loop in _border_loops(triangles) if _around(points, loop) < longest]
    if kept is not None and len(kept):
        places, same = point_tree(kept), _SAME_OPENING * longest
        small = [loop for loop in small if places.nearest(points[loop])[1].mean() > same]
    return _capped(points, triangles, small)


def closed_along(
    points: numpy.ndarray, triangles: numpy.ndarray, line: numpy.ndarray
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # With a lid on the opening whose vertices are the places of the line. Where else the surface is
    # wrong does not matter here.
    ends, count = half_edges(triangles), len(points)
    border = ends[~numpy.isin(ends @ (count, 1), ends @ (1, count))]
    away = point_tree(line).nearest(points[border.ravel()])[1].reshape(-1, 2).max(axis=1)
    rim = border[away < _ON_LINE * numpy.ptp(line, axis=0).max()]
    lid = numpy.column_stack((rim[:, ::-1], numpy.full(len(rim), count)))
    return (
        numpy.concatenate((points, points[rim[:, :1]].mean(axis=0))),
        numpy.concatenate((triangles, lid.astype(triangles.dtype))),
    )


def _around(points: numpy.ndarray, loop: list[int]) -> float:
    corners = points[loop]
    return float(numpy.linalg.norm(corners - numpy.roll(corners, -1, axis=0), axis=1).sum())


def _disagrees(triangles: numpy.ndarray) -> bool:
    # Neighbours that face opposite ways: the surface has no outside to work with.
    ends = half_edges(triangles)
    return len(numpy.unique(ends, axis=0)) != len(ends)


def _border_loops(triangles: numpy.ndarray) -> list[list[int]]:
    ends = half_edges(triangles)
    count = int(triangles.max(initial=-1)) + 1
    met = numpy.isin(ends[:, 1] * count + ends[:, 0], ends[:, 0] * count + ends[:, 1])
    following: dict[int, list[int]] = {}
    for start, end in ends[~met].tolist():
        following.setdefault(end, []).append(start)
    loops = []
    while following:
        loops += _loops_from(next(reversed(following)), following)
    return loops


def _loops_from(start: int, following: dict[int, list[int]]) -> list[list[int]]:
    # Takes the ways out as it goes. Where openings touch, it comes by more than once, and each time
    # one of them is all around.
    loops, way, at = [], [start], {start: 0}
    while way:
        ahead = following[way[-1]].pop()
        if not following[way[-1]]:
            del following[way[-1]]
        if ahead not in at:
            at[ahead] = len(way)
            way.append(ahead)
            continue
        loops.append(way[at[ahead] :])
        # What is before it goes on from there.
        way = way[: at[ahead] + 1] if at[ahead] else []
        at = {place: number for number, place in enumerate(way)}
    return loops


def _capped(
    points: numpy.ndarray, triangles: numpy.ndarray, loops: Iterable[list[int]]
) -> tuple[numpy.ndarray, numpy.ndarray]:
    middles, added = [], []
    for loop in loops:
        if len(loop) == 3:
            added.append(tuple(loop))
            continue
        middle = len(points) + len(middles)
        middles.append(points[loop].mean(axis=0))
        added += [
            (here, following, middle)
            for here, following in zip(loop, loop[1:] + loop[:1], strict=True)
        ]
    if middles:
        points = numpy.concatenate((points, numpy.array(middles)))
    if added:
        triangles = numpy.concatenate((triangles, numpy.array(added, dtype=triangles.dtype)))
    return points, triangles


def _tear_loops(
    points: numpy.ndarray,
    triangles: numpy.ndarray,
    longest: float,
    spacing: float,
    changed: numpy.ndarray | None,
) -> tuple[list[list[int]], list[int]]:
    # Loops that do not touch, each around a tear no other one closes, and the vertices of all that
    # were found. After the first round only what is near `changed` can still hide one.
    real = len(points)
    points, triangles = _capped(points, triangles, _border_loops(triangles))
    graph = _tunnel_graph(points, triangles, real)
    starts = _search_starts(graph, points[:real], spacing)
    if changed is not None:
        starts = _beside(points, starts, changed, longest / 2)
    searched = (_shortest_loop(graph, start, longest / 2) for start in starts)
    found = [loop for loop in searched if loop]
    normals = _vertex_normals(points, triangles)

    used: set[int] = set()
    closed: dict[int, int] = {}
    loops = []
    for loop in sorted(found, key=lambda loop: loop.length):
        vertices = loop.vertices
        if len(vertices) < 3 or len(set(vertices)) != len(vertices) or used.intersection(vertices):
            continue
        if loop.length > _THREAD_SHARE * longest and _holds_material(points, normals, vertices):
            continue
        left = loop.tunnels
        while left and left.bit_length() in closed:
            left ^= closed[left.bit_length()]
        if not left:
            continue
        closed[left.bit_length()] = left
        loops.append(vertices)
        used.update(vertices)
        used.update(way[0] for vertex in vertices for way in graph.around[vertex])
    return loops, [vertex for loop in found for vertex in loop.vertices]


def _search_starts(graph: _Graph, points: numpy.ndarray, spacing: float) -> list[int]:
    # Every loop around a tunnel crosses one of these edges. One start per cell is enough.
    starts = numpy.unique(graph.ends[[tunnels != 0 for tunnels in graph.tunnels]])
    starts = starts[starts < len(points)]
    cells = numpy.floor(points[starts] / spacing).astype(numpy.int64)
    return starts[numpy.unique(cells, axis=0, return_index=True)[1]].tolist()


def _beside(
    points: numpy.ndarray, starts: list[int], places: numpy.ndarray, reach: float
) -> list[int]:
    tree = point_tree(places)
    return [start for start in starts if tree.find(points[start])[2] <= reach]


def _vertex_normals(points: numpy.ndarray, triangles: numpy.ndarray) -> numpy.ndarray:
    a, b, c = (points[triangles[:, corner]] for corner in range(3))
    faces = numpy.repeat(cross(b - a, c - a), 3, axis=0)
    return vertex_sum(len(points), triangles.ravel(), faces)


def _holds_material(points: numpy.ndarray, normals: numpy.ndarray, loop: list[int]) -> bool:
    # Around a rod the surface faces away from the middle of the loop; in a hole, towards it.
    outward = points[loop] - points[loop].mean(axis=0)
    return bool((normals[loop] * outward).sum() > 0)


def _tunnel_graph(points: numpy.ndarray, triangles: numpy.ndarray, real: int) -> _Graph:
    # A tree over the vertices and one over the triangles leave two edges per tunnel out. A loop
    # goes around a tunnel when it crosses the closed strip of one of those edges once.
    count = len(points)
    edges = surface_edges(triangles)
    ends = edges.pairs
    left, right = edges.left.tolist(), edges.right.tolist()
    first, second = ends[:, 0].tolist(), ends[:, 1].tolist()
    around: list[list[int]] = [[] for _ in range(count)]
    for edge, (one, other) in enumerate(zip(first, second, strict=True)):
        around[one].append(edge)
        around[other].append(edge)
    in_tree = set(_spanning_tree(around, first, second)[1].values())

    beside: list[list[int]] = [[] for _ in triangles]
    for edge, (one, other) in enumerate(zip(left, right, strict=True)):
        if edge not in in_tree:
            beside[one].append(edge)
            beside[other].append(edge)
    visited, reached_by = _spanning_tree(beside, left, right)
    in_strip = set(reached_by.values())

    tunnels = [0] * len(first)
    crossing = [0] * len(triangles)
    bit = 1
    for edge in range(len(first)):
        if edge not in in_tree and edge not in in_strip:
            tunnels[edge] = bit
            crossing[left[edge]] ^= bit
            crossing[right[edge]] ^= bit
            bit <<= 1
    for face in reversed(visited):
        edge = reached_by.get(face)
        if edge is not None:
            tunnels[edge] = crossing[face]
            crossing[left[edge] + right[edge] - face] ^= crossing[face]

    lengths = numpy.linalg.norm(points[ends[:, 0]] - points[ends[:, 1]], axis=1)
    # The caps over open borders only complete the surface: no loop runs across them.
    lengths[(ends >= real).any(axis=1)] = _NEVER
    ways: list[list[tuple[int, float, int]]] = [[] for _ in range(count)]
    for one, other, length, crossed in zip(first, second, lengths.tolist(), tunnels, strict=True):
        ways[one].append((other, length, crossed))
        ways[other].append((one, length, crossed))
    return _Graph(ends, tunnels, ways)


def _spanning_tree(
    around: list[list[int]], first: list[int], second: list[int]
) -> tuple[list[int], dict[int, int]]:
    # The places in the order they were reached, and the edge each one was reached by.
    seen = bytearray(len(around))
    visited: list[int] = []
    reached_by: dict[int, int] = {}
    for root in range(len(around)):
        if seen[root]:
            continue
        seen[root] = 1
        waiting = [root]
        for place in waiting:
            for edge in around[place]:
                other = first[edge] + second[edge] - place
                if not seen[other]:
                    seen[other] = 1
                    reached_by[other] = edge
                    waiting.append(other)
        visited += waiting
    return visited, reached_by


def _shortest_loop(graph: _Graph, start: int, reach: float) -> _Loop | None:
    # The first two ways to the same vertex that pass on different sides of a tunnel.
    distance, side = {start: 0.0}, {start: 0}
    came_from: dict[int, int] = {}
    waiting = [(0.0, start)]
    done: set[int] = set()
    best, meeting = 2 * reach, None
    while waiting:
        far, vertex = heapq.heappop(waiting)
        if vertex in done:
            continue
        if 2 * far > best:
            break
        done.add(vertex)
        here = side[vertex]
        for other, length, tunnels in graph.around[vertex]:
            step = far + length
            if other not in done:
                if step < distance.get(other, reach):
                    distance[other], side[other], came_from[other] = step, here ^ tunnels, vertex
                    heapq.heappush(waiting, (step, other))
            elif side[other] != here ^ tunnels and distance[other] + step < best:
                best = distance[other] + step
                meeting = (*sorted((vertex, other)), here ^ tunnels ^ side[other])
    if meeting is None:
        return None
    one, other = (_way_back(came_from, end) for end in meeting[:2])
    while len(one) > 1 and len(other) > 1 and one[-2] == other[-2]:
        one.pop()
        other.pop()
    return _Loop(best, meeting[2], one + other[-2::-1])


def _way_back(came_from: dict[int, int], vertex: int) -> list[int]:
    way = [vertex]
    while vertex in came_from:
        vertex = came_from[vertex]
        way.append(vertex)
    return way


def _cut(
    points: numpy.ndarray, triangles: numpy.ndarray, loops: list[list[int]]
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The triangles on the left of each loop get their own copy of it, and both sides are capped.
    on_loop = numpy.zeros(len(points), dtype=bool)
    on_loop[[vertex for loop in loops for vertex in loop]] = True
    corners = {
        int(face): triangles[face].tolist()
        for face in numpy.flatnonzero(on_loop[triangles].any(axis=1))
    }
    faces_at: dict[int, list[int]] = {}
    for face, vertices in corners.items():
        for vertex in vertices:
            if on_loop[vertex]:
                faces_at.setdefault(vertex, []).append(face)

    copies: list[int] = []
    sides, changes = [], []
    for loop in loops:
        turns = zip(loop[-1:] + loop[:-1], loop, loop[1:] + loop[:1], strict=True)
        left = [
            _faces_between(corners, faces_at[vertex], vertex, after, before)
            for before, vertex, after in turns
        ]
        if None in left:
            continue
        copied = [len(points) + len(copies) + step for step in range(len(loop))]
        copies += loop
        for vertex, copy, faces in zip(loop, copied, left, strict=True):
            changes += [(face, corners[face].index(vertex), copy) for face in faces]
        sides += [copied[::-1], loop]
    triangles = triangles.copy()
    for face, corner, copy in changes:
        triangles[face, corner] = copy
    return _capped(numpy.concatenate((points, points[copies])), triangles, sides)


def _faces_between(
    corners: dict[int, list[int]], faces: list[int], vertex: int, start: int, end: int
) -> list[int] | None:
    # None when the surface ends in between, where a cut would not have two sides.
    following = {}
    for face in faces:
        at = corners[face].index(vertex)
        following[corners[face][(at + 1) % 3]] = (face, corners[face][(at + 2) % 3])
    between = []
    here = start
    while here != end:
        if here not in following:
            return None
        face, here = following.pop(here)
        between.append(face)
    return between
