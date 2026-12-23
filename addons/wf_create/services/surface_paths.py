# The cheapest way between two vertices along the edges of a mesh.
import heapq
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


class VertexCosts(Protocol):
    def __getitem__(self, vertex: int) -> float: ...


@dataclass(frozen=True)
class Roads:
    points: Sequence[Sequence[float]]
    neighbours: Sequence[Sequence[int]]


def cheapest_path(  # noqa: PLR0913, PLR0917 - the two ends and how far to look for a way
    roads: Roads,
    start: int,
    goal: int,
    costs: VertexCosts,
    visits: int,
    dearest: float = math.inf,
) -> list[int] | None:
    # No vertex costs less than 1, so what is left to go is at least the straight way: vertices
    # away from the goal are not worth a look.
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
                whole = cost + step + math.dist(points[other], end)
                if whole <= dearest:
                    best[other] = cost + step
                    before[other] = vertex
                    heapq.heappush(waiting, (whole, cost + step, other))
    return None
