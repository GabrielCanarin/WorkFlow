# Two vertices more or fewer on the border of a mesh. A column of quads that starts there opens into
# two, or two close into one, and a few rows further in the mesh is as it was.
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Self

import numpy

from ...services.surface_grid import Grid
from ..quad_mesh import QuadMesh

# How far the two sides of a column that opens go apart, as a share of the way to the next one: at
# its end, and how much more at the border.
_NARROW, _WIDER = 0.1, 0.4


@dataclass(frozen=True)
class Way:
    # Straight from a vertex of the border into the mesh, with the quads beside every step of it
    # and the vertices across them.
    vertices: list[int]
    left: list[int]
    right: list[int]
    beside_left: list[int]
    beside_right: list[int]

    @classmethod
    def into(cls, mesh: QuadMesh, grid: Grid, start: int, steps: int) -> Self | None:
        # None where it is not straight for so many steps.
        if grid.valence[start] != 3:
            return None
        leaving = numpy.flatnonzero(grid.start == start)
        sides = [side for side in leaving.tolist() if grid.uses[grid.edge.ravel()[side]] == 2]
        if len(sides) != 1:
            return None
        while len(sides) < steps:
            following = int(grid.straight_on[sides[-1]])
            if following < 0:
                return None
            sides.append(following)
        vertices = [start, *grid.end[sides].tolist()]
        inside = vertices[1:]
        if grid.border[inside].any() or grid.valence[inside[-1]] != 4:
            return None
        if len(set(vertices)) != len(vertices):
            return None
        left = [side // 4 for side in sides]
        right = [int(side) // 4 for side in grid.across[sides]]
        return cls(
            vertices,
            left,
            right,
            _across(mesh.quads, vertices, left, ahead=-1),
            _across(mesh.quads, vertices, right, ahead=1),
        )


def opened(mesh: QuadMesh, way: Way) -> QuadMesh:
    # The new vertices of the border go on both sides of its first one.
    vertices, steps, count = way.vertices, len(way.left), len(mesh.points)
    points, quads = mesh.points, mesh.quads.copy()
    left = [count + 2 * step for step in range(steps)]
    right = [vertex + 1 for vertex in left]
    for names, beside in ((left, way.left), (right, way.right)):
        for step in range(steps):
            for quad in {beside[step], beside[max(step - 1, 0)]}:
                quads[quad][quads[quad] == vertices[step]] = names[step]
    share = _NARROW + _WIDER * (1 - numpy.arange(steps) / steps)[:, None]
    here = points[vertices[:-1]]
    new = numpy.empty((2 * steps, 3))
    new[::2] = here + share * (points[way.beside_left[:-1]] - here)
    new[1::2] = here + share * (points[way.beside_right[:-1]] - here)
    added = [(vertices[-1], left[-1], vertices[-2], right[-1])]
    for step in range(steps - 1):
        here, after = vertices[step], vertices[step + 1]
        added.append((left[step + 1], left[step], here, after))
        added.append((after, here, right[step], right[step + 1]))
    return QuadMesh(numpy.concatenate((points, new)), numpy.concatenate((quads, added)))


def closed(mesh: QuadMesh, grid: Grid, way: Way) -> QuadMesh | None:
    # The neighbours of its first vertex on the border go into it. None where there is no room. The
    # vertices that are left without a quad stay where they are.
    left, right = way.beside_left, way.beside_right
    if len({*way.vertices, *left, *right}) != 3 * len(way.vertices):
        return None
    inside = left[1:-1] + right[1:-1]
    if (grid.valence[inside] != 4).any() or grid.border[left[1:] + right[1:]].any():
        return None
    if (grid.valence[[left[0], right[0]]] != 3).any():
        return None
    names = numpy.arange(len(mesh.points))
    names[left[:-1]] = names[right[:-1]] = way.vertices[:-1]
    kept = numpy.ones(len(mesh.quads), dtype=bool)
    kept[way.left + way.right] = False
    last = (way.vertices[-2], right[-1], way.vertices[-1], left[-1])
    return QuadMesh(mesh.points, numpy.concatenate((names[mesh.quads[kept]], [last])))


def _across(
    quads: numpy.ndarray, vertices: Sequence[int], beside: Sequence[int], *, ahead: int
) -> list[int]:
    # Of every vertex of a way the one on the other side of the quads beside it. `ahead`: which way
    # round a quad it comes after the vertex at the start of a step.
    found = []
    for step, vertex in enumerate(vertices):
        last = step == len(beside)
        quad = quads[beside[step - 1 if last else step]].tolist()
        found.append(quad[(quad.index(vertex) + (-ahead if last else ahead)) % 4])
    return found
