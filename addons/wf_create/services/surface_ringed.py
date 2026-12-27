# A row more around a patch of quads, inside it, which closes and adds nothing to the rest.
from dataclasses import replace

import numpy

from .surface_grid import Grid
from .surface_support import NARROW, Supported
from .surface_topology import vertex_sum

# How far from the outline the new row is, as a share of the way to the next one.
_INSET = 1 - 1.2 * NARROW
_SMOOTH_ROUNDS = 40


def outline(grid: Grid, chosen: numpy.ndarray) -> numpy.ndarray:
    # The edges with a chosen quad on one side and another one on the other.
    inside = numpy.bincount(grid.edge[chosen].ravel(), minlength=len(grid.pairs))
    return (inside == 1) & (grid.uses == 2)


def without_notches(grid: Grid, chosen: numpy.ndarray) -> numpy.ndarray:
    # Nor places where the outline touches itself at a corner. Nothing where they do not end.
    chosen = chosen.copy()
    most = numpy.where(grid.border, 1, 2)
    for _ in range(_SMOOTH_ROUNDS):
        rim = outline(grid, chosen)
        beside = numpy.bincount(grid.edge[chosen].ravel(), minlength=len(grid.pairs))[grid.edge] > 0
        notch = ~chosen & ((beside[:, 0] & beside[:, 2]) | (beside[:, 1] & beside[:, 3]))
        turns = numpy.bincount(grid.pairs[rim].ravel(), minlength=len(grid.valence))
        pinched = (turns > most)[grid.quads].any(axis=1) & ~chosen
        if not notch.any() and not (turns > most).any():
            return chosen
        chosen |= notch | pinched
    return numpy.zeros_like(chosen)


def inset(mesh: Supported, grid: Grid, chosen: numpy.ndarray) -> Supported:
    points, quads, count = mesh.points, mesh.quads, len(mesh.points)
    border = outline(grid, chosen)
    rim = numpy.unique(grid.pairs[border])
    inner = numpy.full(count, -1)
    inner[rim] = count + numpy.arange(len(rim))
    added = points[rim] + _INSET * (_inwards(points, grid, chosen, border)[rim] - points[rim])
    faces = quads.copy()
    faces[chosen] = numpy.where(inner[quads[chosen]] >= 0, inner[quads[chosen]], quads[chosen])
    around = []
    for corner in range(4):
        some = chosen & border[grid.edge[:, corner]]
        a, b = quads[some, corner], quads[some, (corner + 1) % 4]
        around.append(numpy.stack((a, b, inner[b], inner[a]), axis=1))
    turns = numpy.bincount(grid.pairs[border].ravel(), minlength=count)
    on = mesh.seam.on[rim] & (turns[rim] == 1)[:, None]
    return replace(
        mesh,
        points=numpy.concatenate((points, added)),
        quads=numpy.concatenate((faces, *around)),
        seam=replace(mesh.seam, on=numpy.concatenate((mesh.seam.on, on))),
    )


def _inwards(
    points: numpy.ndarray, grid: Grid, chosen: numpy.ndarray, border: numpy.ndarray
) -> numpy.ndarray:
    # For each vertex of the outline the ones next to it inside, or the one across the quad where
    # the outline turns.
    count = len(points)
    within = numpy.unique(grid.edge[chosen])
    within = grid.pairs[within[~border[within]]]
    within = numpy.concatenate((within, within[:, ::-1]))
    inside = grid.quads[chosen]
    corners = numpy.stack((inside.ravel(), numpy.roll(inside, 2, axis=1).ravel()), axis=1)
    alone = numpy.bincount(within[:, 0], minlength=count)[corners[:, 0]] == 0
    start, end = numpy.concatenate((within, corners[alone])).T
    met = numpy.maximum(numpy.bincount(start, minlength=count), 1)
    return vertex_sum(count, start, points[end]) / met[:, None]
