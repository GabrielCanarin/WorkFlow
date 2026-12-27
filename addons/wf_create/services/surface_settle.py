# Moves the vertices of a row onto its line, and the rows around it go straight and evenly from one
# to the next. No quad is added or taken out, and none is left folded that was not.
from collections.abc import Mapping

import numpy
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from .surface_fit import Hold, on_surface
from .surface_grid import Grid, side_of_quads
from .surface_squares import along_edges, edge_vertices
from .surface_topology import (
    corner_shape,
    grown,
    neighbour_mean,
    quad_vertex_normals,
)

_ROUNDS = 60
# The rows reach their corners in this many rounds, so that the others have time to make room.
_ARRIVE = 15
_STRAIGHT, _EVEN, _AROUND = 0.5, 0.15, 0.3
# Up to how many rows away from the ones that are kept the others bend with them.
_BEND_WITH = 3
# The sine of the sharpest corner a move may leave, how much sharper it may make one that was sharp
# already, and how far a quad may turn.
_SHARPEST, _SHARPER, _TURN = 0.3, 0.98, 0.3
_NOTHING = 1e-4
_UNSPOIL_ROUNDS = 25


def arranged(  # noqa: PLR0913, PLR0917 - the quads, where some of them go and what holds them
    points: numpy.ndarray,
    grid: Grid,
    seats: Mapping[int, KDTree],
    kept: numpy.ndarray,
    walls: BVHTree,
    hold: Hold,
) -> numpy.ndarray:
    # Every vertex with a seat goes to its line little by little, and the others make room.
    quads, quad = grid.quads, side_of_quads(points, grid)
    seated = numpy.zeros(len(points), dtype=bool)
    seated[list(seats)] = True
    straightened = _Straightened(points, grid, seated, kept)
    for number in range(_ROUNDS):
        moved = points + straightened.shift(points)
        moved = on_surface(moved, straightened.free & ~kept, quads, walls, quad)
        share = min(1, (number + 1) / _ARRIVE)
        for vertex, line in seats.items():
            seat = numpy.array(line.find(moved[vertex].tolist())[0])
            moved[vertex] = points[vertex] + share * (seat - points[vertex])
        points = unspoiled(points, hold(moved), quads)
    return points


class _Straightened:
    def __init__(
        self,
        points: numpy.ndarray,
        grid: Grid,
        seated: numpy.ndarray,
        kept: numpy.ndarray,
    ) -> None:
        self._grid = grid
        side = numpy.flatnonzero(grid.straight_on >= 0)
        before, after = grid.start[side], grid.end[grid.straight_on[side]]
        once = before < after
        # Each regular vertex twice, between the two pairs of vertices opposite each other.
        self._middle = grid.end[side][once]
        self._before, self._after = before[once], after[once]
        self.free = ~seated & ~grid.border
        # The row on each side of what the user drew bends with it.
        away = _rows_away(kept, grid.pairs)
        self._loose = numpy.clip((away - 1) / (_BEND_WITH - 1), 0, 1)[:, None]
        self._irregular = self.free.copy()
        self._irregular[self._middle] = False
        held, sliding, beside = edge_vertices(points, grid.quads)
        self._held = held[~seated[held]]
        self._sliding, self._beside = sliding[~seated[sliding]], beside[~seated[sliding]]

    def shift(self, points: numpy.ndarray) -> numpy.ndarray:
        shift = numpy.zeros_like(points)
        here, before, after = (points[at] for at in (self._middle, self._before, self._after))
        across = after - before
        length = (across * across).sum(axis=1) + 1e-20
        share = numpy.clip(((here - before) * across).sum(axis=1) / length, 0, 1)
        uneven = (((before + after) / 2 - here) * across).sum(axis=1) / length
        numpy.add.at(
            shift,
            self._middle,
            _STRAIGHT * (before + share[:, None] * across - here)
            + _EVEN * uneven[:, None] * across,
        )
        around = neighbour_mean(points, self._grid.pairs) - points
        shift[self._irregular] = _AROUND * around[self._irregular]
        shift[self._grid.border] = 0
        # The edges of the shape that no row was matched to stay where they are.
        shift[self._held] = 0
        shift *= self._loose
        ways = points[self._beside] - points[self._sliding, None]
        shift[self._sliding] = along_edges(shift[self._sliding], ways)
        facing = quad_vertex_normals(points, self._grid.quads)
        return shift - (shift * facing).sum(axis=1)[:, None] * facing


def _rows_away(kept: numpy.ndarray, pairs: numpy.ndarray) -> numpy.ndarray:
    away, reached = numpy.full(len(kept), _BEND_WITH), kept
    for number in range(_BEND_WITH):
        away[reached] = numpy.minimum(away[reached], number)
        reached = grown(reached, pairs)
    return away


def unspoiled(before: numpy.ndarray, moved: numpy.ndarray, quads: numpy.ndarray) -> numpy.ndarray:
    # Nobody goes where a quad would be spoiled.
    normals, sines = corner_shape(before[quads])
    allowed = numpy.minimum(_SHARPEST, _SHARPER * sines.min(axis=1) - _NOTHING)
    back = numpy.zeros(len(before), dtype=bool)
    for _ in range(_UNSPOIL_ROUNDS):
        turned, sharp = corner_shape(moved[quads])
        spoiled = (sharp.min(axis=1) < allowed) | ((turned * normals).sum(axis=1) < _TURN)
        spoiled &= ~back[quads].all(axis=1)
        if not spoiled.any():
            break
        back[quads[spoiled]] = True
        moved = numpy.where(back[:, None], before, moved)
    return moved
