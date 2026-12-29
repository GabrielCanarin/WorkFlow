# The cheapest way between two vertices along the edges of a mesh.
import heapq
import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Protocol, Self

import numpy

from . import native
from .surface_topology import neighbour_lists, neighbour_rows


class VertexCosts(Protocol):
    def __getitem__(self, vertex: int) -> float: ...


@dataclass(frozen=True)
class Roads:
    points: Sequence[Sequence[float]]
    neighbours: Sequence[Sequence[int]]
    # The same neighbours one after the other, and where the ones of each vertex start.
    rows: tuple[numpy.ndarray, numpy.ndarray] | None = None

    @classmethod
    def over(cls, points: numpy.ndarray, pairs: numpy.ndarray) -> Self:
        # Along these edges. The lists are only made where the compiled search is missing.
        if native.LIBRARY:
            return cls(points, (), neighbour_rows(len(points), pairs))
        return cls(points.tolist(), neighbour_lists(len(points), pairs))

    @cached_property
    def search(self) -> native.PathSearch:
        return native.PathSearch(
            numpy.array(self.points), self.rows or native.rows(self.neighbours)
        )


def cheapest_path(
    roads: Roads,
    start: int,
    goal: int,
    costs: VertexCosts,
    visits: int,
) -> list[int] | None:
    # Costs in an array are looked up by the compiled search, which finds the same way.
    # No vertex costs less than 1, so what is left to go is at least the straight way: vertices
    # away from the goal are not worth a look.
    if native.LIBRARY and isinstance(costs, numpy.ndarray):
        return roads.search(start, goal, costs, visits)
    points, neighbours = roads.points, roads.neighbours
    end = points[goal]
    best = {start: 0.0}
    before: dict[int, int] = {}
    waiting = [(0.0, 0.0, start)]
    while waiting and visits > 0:
        _, cost, vertex = heapq.heappop(waiting)
        if vertex == goal:
            path = [goal]
            while path[-1] != start:
                path.append(before[path[-1]])
            return path[::-1]
        if cost > best[vertex]:
            continue
        visits -= 1
        for other in neighbours[vertex]:
            step = math.dist(points[vertex], points[other]) * (costs[vertex] + costs[other]) / 2
            if cost + step < best.get(other, math.inf):
                best[other] = cost + step
                before[other] = vertex
                whole = cost + step + math.dist(points[other], end)
                heapq.heappush(waiting, (whole, cost + step, other))
    return None
