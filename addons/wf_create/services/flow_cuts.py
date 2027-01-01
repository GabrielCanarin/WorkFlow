# The cuts that divide a mesh into parts: where a stroke goes through it, and the same cuts for the
# engine. They are kept with the lines drawn over the mesh. One that goes over a mirror is kept on
# one side of it, and the other side is its reflection.
from collections.abc import Sequence
from dataclasses import replace

import bpy
import numpy
from mathutils import Matrix

from ..core.mirror import Plane
from .flow_lines import Drawn, mirrors_on, read_lines, store_lines
from .knife import Stroke, View, cuts_of
from .mesh_data import triangle_corners, vertex_positions
from .polylines import Line
from .sections import Cut
from .surface_drawn import kept_part, repeated
from .surface_topology import in_one_place

# As a share of the size of a mesh: vertices this close are one.
_SAME_PLACE = 1e-6
# As a share of the length of a cut: one that stays this close to a mirror runs along it, and what
# is shorter than this on one side of it is nothing.
_ALONG, _SCRAP = 0.03, 0.02


def cut_through(
    evaluated: bpy.types.Object, to_scene: Matrix, view: View, stroke: Stroke
) -> list[Line]:
    # view and stroke are in the scene, the cuts in the space of the mesh.
    mesh = evaluated.to_mesh()
    try:
        points, triangles = vertex_positions(mesh).astype(numpy.float64), triangle_corners(mesh)
    finally:
        evaluated.to_mesh_clear()
    first, same = in_one_place(points, _SAME_PLACE)
    placed, back = _placed(points[first], to_scene), to_scene.inverted()
    return [
        Line(_placed(line.points, back), line.closed)
        for line in cuts_of(placed, same[triangles], view, stroke)
    ]


def add_cuts(
    source: bpy.types.Object,
    cuts: Sequence[Line],
    start: numpy.ndarray,
    *,
    around: bool = False,
    mirrored: bool = True,
) -> None:
    # start: where the stroke began, which tells the side that is repeated.
    on = mirrors_on(source)
    found = [Drawn(cut.points, cut.closed, cut=True, around=around) for cut in cuts]
    for plane in on:
        side = replace(plane, side=1 if start[plane.axis] >= plane.place else -1)
        found = [part for cut in found for part in _beside(cut, side, mirrored)]
    store_lines(source, [*read_lines(source), *found])


def cuts_in_engine(source: bpy.types.Object, to_local: Matrix, on: Sequence[Plane]) -> list[Cut]:
    to_engine, found = to_local.inverted(), []
    for cut in read_lines(source):
        if not cut.cut:
            continue
        parts = [cut]
        for plane in on:
            # The mirror may be on since after it was drawn.
            parts = [side for part in parts for side in _beside(part, plane, mirrored=False)]
        for part in parts:
            lines: list[Line] = [part]
            for plane in part.mirrors:
                if plane not in on:
                    lines = [copy for line in lines for copy in repeated(line, plane)]
            # What runs along a mirror has no other side.
            alone = any(plane not in part.mirrors and not _is_along(part, plane) for plane in on)
            placed = [Line(_placed(line.points, to_engine), line.closed) for line in lines]
            found += [Cut(line, alone, cut.around) for line in placed]
    return found


def _beside(cut: Drawn, plane: Plane, mirrored: bool) -> list[Drawn]:
    # Both sides of a mesh that is mirrored are alike, so a cut that goes over the mirror is too.
    if any(mirror.axis == plane.axis for mirror in cut.mirrors):
        return [cut]
    away = cut.points[:, plane.axis] - plane.place
    if _is_along(cut, plane):
        points = cut.points.copy()
        points[:, plane.axis] = plane.place
        return [replace(cut, points=points)]
    if not mirrored and not away.min() < 0 < away.max():
        return [cut]
    return [
        replace(cut, points=part.points, closed=part.closed, mirrors=(*cut.mirrors, plane))
        for part in kept_part(cut, plane)
        if part.length > _SCRAP * cut.length
    ]


def _is_along(cut: Line, plane: Plane) -> bool:
    return bool(numpy.abs(cut.points[:, plane.axis] - plane.place).max() < _ALONG * cut.length)


def _placed(points: numpy.ndarray, matrix: Matrix) -> numpy.ndarray:
    whole = numpy.array(matrix)
    return points @ whole[:3, :3].T + whole[:3, 3]
