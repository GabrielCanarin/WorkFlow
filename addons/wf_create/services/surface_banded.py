# Rows of quads that begin and end with the corner they hold: the quads beside it are laid out anew
# inside their outline, and what is around them keeps its own.
from collections.abc import Sequence

import numpy

from .surface_grid import Grid, lengths_of
from .surface_ringed import inset, outline, without_notches
from .surface_support import Supported

# The fewest quads along a corner for a band, and against the root of all there are.
_FEWEST, _LONG = 20, 0.16
# A corner that is worth less than this gets none.
_STRONG = 80.0
# In quads: how wide the ones beside a corner have to be, and the share of them that have to.
_WIDE, _ROOMY = 0.55, 0.8
# The share of a band that may be added to round its outline off, and of all the quads in bands.
_FILLED, _SHARE = 0.15, 0.12


def banded(mesh: Supported, worth: Sequence[float], most: int) -> Supported:
    # `worth` is how much each line deserves a band. The ones that were split have no room for it.
    points, quads = mesh.points, mesh.quads
    grid = Grid.of(quads, len(points))
    lengths = lengths_of(points, grid)
    across = numpy.roll(grid.edge, -1, axis=1), numpy.roll(grid.edge, 1, axis=1)
    wide = (lengths[across[0]] + lengths[across[1]]) / 2 > _WIDE * numpy.median(lengths)
    names = (grid.pairs @ (len(points), 1))[grid.edge]
    fewest = max(_FEWEST, _LONG * len(quads) ** 0.5)
    room = min(most - len(quads), round(_SHARE * most))
    chosen = numpy.zeros(len(quads), dtype=bool)
    rows = [row for row in mesh.rows if worth[row.line] >= _STRONG and len(row.vertices) > fewest]
    for row in sorted(rows, key=lambda row: -worth[row.line] * len(row.vertices)):
        along = numpy.sort(numpy.stack((row.vertices[:-1], row.vertices[1:]), axis=1), axis=1)
        on = numpy.isin(names, along @ (len(points), 1))
        band = on.any(axis=1)
        if band.sum() < 2 * len(along) or (wide & on).any(axis=1)[band].mean() < _ROOMY:
            continue
        after = without_notches(grid, chosen | band)
        filled = after.sum() - (chosen | band).sum()
        if after.any() and filled <= _FILLED * band.sum() and outline(grid, after).sum() <= room:
            chosen = after
    return inset(mesh, grid, chosen) if chosen.any() else mesh
