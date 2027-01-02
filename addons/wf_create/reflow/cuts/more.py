# A column that opens gives a cut two vertices more, and needs room behind it. Where one side of an
# open cut has an odd number of them and the other does not, or a part is a narrow strip there, a
# row of quads from the cut to another border gives it one more.
from collections.abc import Sequence
from dataclasses import replace

import numpy

from ...services.polylines import Line
from ...services.surface_gaps import border_loops
from ...services.surface_grid import Grid
from ..quad_mesh import QuadMesh
from ..rows.extra_row import way_across, with_row
from .borders import Part, border_along

# In vertices: how far from the ends of the cut a row starts, but never beyond a third of it. A
# column that closes needs the room.
_FROM_END = 4
# It starts where the quads are at least this wide, as a share of the widest ones.
_WIDE = 0.8
# In quads: what is not deeper than this is a narrow strip.
_NARROW = 2
# How far the two vertices at each end of it go apart, as a share of the way to the next one.
_APART = 0.3


def with_one_more(part: Part, line: Line, cuts: Sequence[Line]) -> Part | None:
    # cuts: all of this part, which keep their vertices, and among them the one that gets one more.
    way = _way(part, line, cuts)
    return None if way is None else _with_row(part, way)


def with_more(part: Part, line: Line, cuts: Sequence[Line], count: int) -> Part:
    # As near as it gets to so many vertices along the cut, where the part is a narrow strip.
    for _ in range(count - len(border_along(part.mesh, line))):
        way = _way(part, line, cuts)
        made = None if way is None or len(way) > _NARROW + 1 else _with_row(part, way)
        if made is None:
            break
        part = made
    return part


def _way(part: Part, line: Line, cuts: Sequence[Line]) -> list[int] | None:
    mesh, border = part.mesh, border_along(part.mesh, line)
    from_end = max(min(_FROM_END, len(border) // 3), 1)
    steps = numpy.linalg.norm(numpy.diff(mesh.points[border], axis=0), axis=1)
    wide = (steps[1:] + steps[:-1])[from_end - 1 : len(border) - from_end - 1]
    if not len(wide):
        return None
    starts = numpy.array(border[from_end:-from_end])[wide >= _WIDE * wide.max()].tolist()
    free = Grid.of(mesh.quads, len(mesh.points)).border
    inside = ~free
    for cut in cuts:
        free[border_along(mesh, cut)] = False
    inside[starts] = inside[free] = True
    return way_across(mesh, starts, numpy.flatnonzero(free).tolist(), inside)


def _with_row(part: Part, way: list[int]) -> Part | None:
    made = with_row(part.mesh, way)
    if made is None:
        return None
    mesh, new = made
    # Both vertices at an end stay on the border.
    points, loops = mesh.points.copy(), border_loops(mesh.quads)
    for end in (way[0], way[-1]):
        place = part.mesh.points[end]
        loop = next(loop for loop in loops if end in loop)
        at = loop.index(end)
        step = 1 if loop[(at + 1) % len(loop)] == new[end] else -1
        before, after = loop[(at - step) % len(loop)], loop[(at + 2 * step) % len(loop)]
        points[end] = place + _APART * (mesh.points[before] - place)
        points[new[end]] = place + _APART * (mesh.points[after] - place)
    return replace(part, mesh=QuadMesh(points, mesh.quads))
