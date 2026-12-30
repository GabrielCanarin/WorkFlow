# One more row of quads along a way of edges from one ring of a mesh to another.
import heapq
from collections import deque
from collections.abc import Collection
from itertools import pairwise

import numpy

from ...services.surface_grid import Grid
from ..quad_mesh import QuadMesh

# What a step costs more when it does not go straight on, and again for how far it turns.
_BEND = 1.5
_TURN = 3
# How far the vertices on both sides of the new row go apart, as a share of the way to the middle of
# the quads there.
_APART = 0.35
_APART_BEHIND = 0.6

Side = tuple[int, int]


def sides_of(quads: numpy.ndarray) -> dict[Side, int]:
    # The quad on each side of each edge, by the way it runs along it.
    return {
        (one, other): number
        for number, quad in enumerate(quads.tolist())
        for one, other in zip(quad, (*quad[1:], quad[0]), strict=True)
    }


def both_ways(line: list[int], *, closed: bool = False) -> set[Side]:
    after = [*line[1:], line[0]] if closed else line[1:]
    along = set(zip(line, after, strict=False))
    return along | {(other, one) for one, other in along}


def way_across(
    mesh: QuadMesh, first: list[int], second: list[int], inside: numpy.ndarray
) -> list[int] | None:
    # The straightest way along edges from one ring to the other through vertices that are inside.
    grid = Grid.of(mesh.quads, len(mesh.points))
    start, end, straight_on = grid.start.tolist(), grid.end.tolist(), grid.straight_on.tolist()
    ways = mesh.points[grid.end] - mesh.points[grid.start]
    ways /= numpy.linalg.norm(ways, axis=1)[:, None] + 1e-12
    leaving: dict[int, list[int]] = {}
    for side, vertex in enumerate(start):
        leaving.setdefault(vertex, []).append(side)
    starts, goals = set(first), set(second)
    waiting = [
        (1.0, side, -1)
        for vertex in first
        for side in leaving.get(vertex, ())
        if end[side] not in starts
    ]
    heapq.heapify(waiting)
    before: dict[int, int] = {}
    while waiting:
        cost, side, previous = heapq.heappop(waiting)
        if side in before:
            continue
        before[side] = previous
        vertex = end[side]
        if vertex in goals:
            return _walked(side, before, start, vertex)
        if vertex in starts or not inside[vertex]:
            continue
        for after in leaving.get(vertex, ()):
            if after in before:
                continue
            bend = _BEND + _TURN * (1 - ways[side] @ ways[after])
            step = 1 + (0 if straight_on[side] == after else bend)
            heapq.heappush(waiting, (cost + step, after, side))
    return None


def _walked(side: int, before: dict[int, int], start: list[int], goal: int) -> list[int] | None:
    way = [goal]
    while side >= 0:
        way.append(start[side])
        side = before[side]
    return way[::-1] if len(set(way)) == len(way) else None


def with_row(mesh: QuadMesh, way: list[int]) -> tuple[QuadMesh, dict[int, int]] | None:
    # The mesh with the row, and the new vertex beside each one of the way. None where the way runs
    # along an open border.
    sides, along = sides_of(mesh.quads), list(pairwise(way))
    if any(side not in sides for side in along):
        return None
    beside = quads_beside(mesh.quads, sides, [sides[side] for side in along], both_ways(way))
    count, points, quads = len(mesh.points), mesh.points.copy(), mesh.quads.copy()
    middles = mesh.points[quads[beside]].mean(axis=1)
    apart = numpy.zeros((len(way), 3))
    for at, vertex in enumerate(way):
        own = middles[(quads[beside] == vertex).any(axis=1)]
        if len(own):
            apart[at] = _APART * (own.mean(axis=0) - points[vertex])
    new = {vertex: count + at for at, vertex in enumerate(way)}
    quads[beside] = renamed(quads[beside], new)
    row = [(one, other, new[other], new[one]) for one, other in along]
    points = numpy.concatenate((points, points[way] + apart))
    points[way] -= apart * _APART_BEHIND
    return QuadMesh(points, numpy.concatenate((quads, row))), new


def quads_beside(
    quads: numpy.ndarray, sides: dict[Side, int], first: Collection[int], line: set[Side]
) -> list[int]:
    # From the first ones round the vertices of the line, never across the line.
    touched = {vertex for side in line for vertex in side}
    found, waiting = dict.fromkeys(first), deque(dict.fromkeys(first))
    while waiting:
        quad = quads[waiting.popleft()].tolist()
        for one, other in zip(quad, (*quad[1:], quad[0]), strict=True):
            if (one, other) in line or not (one in touched or other in touched):
                continue
            beyond = sides.get((other, one))
            if beyond is not None and beyond not in found:
                found[beyond] = None
                waiting.append(beyond)
    return sorted(found)


def renamed(quads: numpy.ndarray, names: dict[int, int]) -> numpy.ndarray:
    return numpy.array([[names.get(vertex, vertex) for vertex in quad] for quad in quads.tolist()])
