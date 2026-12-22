# Closes the tears an AI mesh is full of. A tear smaller than a few quads is a tunnel through the
# surface, and every tunnel forces irregular vertices around it. The shortest loop around each one
# is cut open and both sides are capped, which leaves the shape as it was.
import heapq
from collections.abc import Iterable
from dataclasses import dataclass

import numpy

from .surface_topology import connected_labels, cross, half_edges, vertex_sum

_ROUNDS = 12
# Around a rod the same cut would break it in two: only a thread this thin is a mistake.
_THREAD_SHARE = 0.3
_NEVER = 1e9


@dataclass(frozen=True)
class _Loop:
    length: float
    # Which tunnels it goes around, as bits: two loops with the same ones close the same tear.
    tunnels: int
    vertices: list[int]


@dataclass(frozen=True)
class _Graph:
    first: list[int]
    second: list[int]
    lengths: list[float]
    tunnels: list[int]
    around: list[list[int]]


def close_tears(
    points: numpy.ndarray, triangles: numpy.ndarray, longest: float, spacing: float
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # `longest` is the loop around the largest tear, `spacing` the distance between searches.
    points, triangles = _single_fans(points, _without_crowded_edges(triangles))
    if not len(triangles) or _disagrees(triangles):
        return points, triangles
    small = [loop for loop in _border_loops(triangles) if _around(points, loop) < longest]
    points, triangles = _capped(points, triangles, small)
    for _ in range(_ROUNDS):
        loops = _tear_loops(points, triangles, longest, spacing)
        if not loops:
            break
        points, triangles = _cut(points, triangles, loops)
    return points, triangles


def _around(points: numpy.ndarray, loop: list[int]) -> float:
    corners = points[loop]
    return float(numpy.linalg.norm(corners - numpy.roll(corners, -1, axis=0), axis=1).sum())


def _without_crowded_edges(triangles: numpy.ndarray) -> numpy.ndarray:
    # Where three walls meet there is no inside: those triangles go and the hole is capped.
    while len(triangles):
        pairs = numpy.sort(half_edges(triangles), axis=1)
        _, edge, uses = numpy.unique(pairs, axis=0, return_inverse=True, return_counts=True)
        crowded = (uses[edge.reshape(-1)] > 2).reshape(-1, 3).any(axis=1)
        if not crowded.any():
            break
        triangles = triangles[~crowded]
    return triangles


def _single_fans(
    points: numpy.ndarray, triangles: numpy.ndarray
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Two sheets that touch at one vertex get a vertex each.
    ends = half_edges(triangles)
    pairs = numpy.sort(ends, axis=1)
    order = numpy.lexsort((pairs[:, 1], pairs[:, 0]))
    pairs = pairs[order]
    shared = numpy.flatnonzero((pairs[1:] == pairs[:-1]).all(axis=1))
    one, other = order[shared], order[shared + 1]
    corner = numpy.arange(triangles.size)
    following = numpy.where(corner % 3 == 2, corner - 2, corner + 1)
    same_way = ends[one, 0] == ends[other, 0]
    label = connected_labels(
        triangles.size,
        numpy.concatenate((one, following[one])),
        numpy.concatenate(
            (
                numpy.where(same_way, other, following[other]),
                numpy.where(same_way, following[other], other),
            )
        ),
    )
    kept, renamed = numpy.unique(label, return_inverse=True)
    return points[triangles.ravel()[kept]], renamed.reshape(-1, 3)


def _disagrees(triangles: numpy.ndarray) -> bool:
    # Neighbours that face opposite ways: the surface has no outside to work with.
    ends = half_edges(triangles)
    return len(numpy.unique(ends, axis=0)) != len(ends)


def _border_loops(triangles: numpy.ndarray) -> list[list[int]]:
    ends = set(map(tuple, half_edges(triangles).tolist()))
    following = {end: start for start, end in ends if (end, start) not in ends}
    loops = []
    while following:
        start, here = following.popitem()
        loop = [start]
        while here != start:
            loop.append(here)
            here = following.pop(here)
        loops.append(loop)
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
    points: numpy.ndarray, triangles: numpy.ndarray, longest: float, spacing: float
) -> list[list[int]]:
    # Loops that do not touch, each around a tear no other one closes.
    real = len(points)
    points, triangles = _capped(points, triangles, _border_loops(triangles))
    graph = _tunnel_graph(points, triangles, real)
    starts = {
        vertex
        for first, second, tunnels in zip(graph.first, graph.second, graph.tunnels, strict=True)
        if tunnels
        for vertex in (first, second)
        if vertex < real
    }
    if not starts:
        return []
    chosen = numpy.array(sorted(starts))
    cells = numpy.floor(points[chosen] / spacing).astype(numpy.int64)
    _, one_per_cell = numpy.unique(cells, axis=0, return_index=True)
    found = [_shortest_loop(graph, start, longest / 2) for start in chosen[one_per_cell].tolist()]
    normals = _vertex_normals(points, triangles)

    used: set[int] = set()
    closed: dict[int, int] = {}
    loops = []
    for loop in sorted(filter(None, found), key=lambda loop: loop.length):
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
        for vertex in vertices:
            for edge in graph.around[vertex]:
                used |= {graph.first[edge], graph.second[edge]}
    return loops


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
    pairs = numpy.sort(half_edges(triangles), axis=1)
    order = numpy.lexsort((pairs[:, 1], pairs[:, 0]))
    ends = pairs[order][::2]
    left, right = (order[::2] // 3).tolist(), (order[1::2] // 3).tolist()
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
    return _Graph(first, second, lengths.tolist(), tunnels, around)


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
    came_by: dict[int, int] = {}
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
        for edge in graph.around[vertex]:
            other = graph.first[edge] + graph.second[edge] - vertex
            step, crossed = far + graph.lengths[edge], side[vertex] ^ graph.tunnels[edge]
            if other not in done:
                if step < distance.get(other, reach):
                    distance[other], side[other], came_by[other] = step, crossed, edge
                    heapq.heappush(waiting, (step, other))
            elif side[other] != crossed and distance[other] + step < best:
                best, meeting = distance[other] + step, (edge, crossed ^ side[other])
    if meeting is None:
        return None
    edge, tunnels = meeting
    one, other = (_way_back(graph, came_by, end) for end in (graph.first[edge], graph.second[edge]))
    while len(one) > 1 and len(other) > 1 and one[-2] == other[-2]:
        one.pop()
        other.pop()
    return _Loop(best, tunnels, one + other[-2::-1])


def _way_back(graph: _Graph, came_by: dict[int, int], vertex: int) -> list[int]:
    way = [vertex]
    while vertex in came_by:
        edge = came_by[vertex]
        vertex = graph.first[edge] + graph.second[edge] - vertex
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
        copied = []
        for before, vertex, after in zip(
            loop[-1:] + loop[:-1], loop, loop[1:] + loop[:1], strict=True
        ):
            copied.append(len(points) + len(copies))
            copies.append(vertex)
            left = _faces_between(corners, faces_at[vertex], vertex, after, before)
            changes += [(face, corners[face].index(vertex), copied[-1]) for face in left]
        sides += [copied[::-1], loop]
    triangles = triangles.copy()
    for face, corner, copy in changes:
        triangles[face, corner] = copy
    return _capped(numpy.concatenate((points, points[copies])), triangles, sides)


def _faces_between(
    corners: dict[int, list[int]], faces: list[int], vertex: int, start: int, end: int
) -> list[int]:
    following = {}
    for face in faces:
        at = corners[face].index(vertex)
        following[corners[face][(at + 1) % 3]] = (face, corners[face][(at + 2) % 3])
    between = []
    here = start
    while here != end:
        face, here = following.pop(here)
        between.append(face)
    return between
