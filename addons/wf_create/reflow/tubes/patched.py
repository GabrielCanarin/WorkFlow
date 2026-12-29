# New quads in the place of old ones, for a mesh that hangs together as well as before.
from typing import NamedTuple

import numpy

from ...services.surface_grid import Grid
from ..quad_mesh import QuadMesh
from .sheet import Sheet


class Patched(NamedTuple):
    # The new quads are the last ones.
    mesh: QuadMesh
    grid: Grid
    # The number each vertex had among the points that were given.
    before: numpy.ndarray


def patched(
    sheet: Sheet, taken: numpy.ndarray, points: numpy.ndarray, quads: numpy.ndarray
) -> Patched | None:
    # taken: the numbers of the quads that go. points: those of the mesh and then the new ones.
    # None where the new quads do not close what the old ones leave open.
    kept = numpy.delete(sheet.mesh.quads, taken, axis=0)
    quads = numpy.concatenate((kept, facing_like(quads, kept)))
    before, numbers = numpy.unique(quads, return_inverse=True)
    mesh = QuadMesh(points[before], numbers.reshape(-1, 4))
    grid = Grid.of(mesh.quads, len(before))
    is_sound = all(
        now <= then for now, then in zip(_unsound(grid), _unsound(sheet.grid), strict=True)
    )
    return Patched(mesh, grid, before) if is_sound else None


def facing_like(quads: numpy.ndarray, others: numpy.ndarray) -> numpy.ndarray:
    # The quads with the same side out as the others they hang together with.
    count = max(quads.max(initial=0), others.max(initial=0)) + 1
    mine, theirs = (
        each.ravel() * count + numpy.roll(each, -1, axis=1).ravel() for each in (quads, others)
    )
    return quads[:, ::-1] if numpy.isin(mine, theirs).any() else quads


def _unsound(grid: Grid) -> tuple[int, int, int]:
    # Open sides, sides of three quads or more, and quads beside each other that face opposite ways.
    sides = grid.start * len(grid.valence) + grid.end
    twice = len(sides) - len(numpy.unique(sides))
    return int((grid.uses == 1).sum()), int((grid.uses > 2).sum()), twice
