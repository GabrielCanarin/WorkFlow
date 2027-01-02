# The cuts that divide a mesh into parts: where a stroke goes through it, and the same cuts for the
# engine. They are kept with the lines drawn over the mesh. One that goes over a mirror is kept on
# one side of it, and the other side is its reflection.
from collections.abc import Sequence
from dataclasses import replace
from itertools import zip_longest

import bpy
import numpy
from mathutils import Matrix

from ..core.mirror import Plane
from .cut_sides import Cut, walls_of
from .flow_lines import Drawn, mirrors_on, read_lines, store_lines
from .knife import Stroke, View, cuts_of
from .mesh_data import triangle_corners, vertex_positions
from .polylines import Line, reflected
from .surface_drawn import kept_part, repeated
from .surface_mirror import with_other_sides
from .surface_topology import joined

# As a share of the length of a cut: one that stays this close to a mirror, and much closer all in
# all, runs along it. What is shorter than this on one side of it is nothing.
_ALONG, _MEAN, _SCRAP = 0.03, 0.005, 0.02


def mesh_to_cut(
    points: numpy.ndarray, triangles: numpy.ndarray, mirrors: Sequence[Plane]
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # With the kept side on both sides of every mirror. The sides of a mesh are seldom exact
    # reflections, and only where they are does the reflection of a cut go through the other one.
    points, triangles = joined(points, triangles)
    return with_other_sides(points, triangles, mirrors) if mirrors else (points, triangles)


def cut_through(
    evaluated: bpy.types.Object,
    to_scene: Matrix,
    view: View,
    stroke: Stroke,
    mirrors: Sequence[Plane],
) -> list[list[Line]]:
    # The view is of the scene, the mirrors and the cuts are in the space of the mesh. The ones
    # through all the walls of one thing are together.
    mesh = evaluated.to_mesh()
    try:
        points, triangles = vertex_positions(mesh).astype(numpy.float64), triangle_corners(mesh)
    finally:
        evaluated.to_mesh_clear()
    points, triangles = mesh_to_cut(points, triangles, mirrors)
    placed, back = _placed(points, to_scene), to_scene.inverted()
    return [
        [Line(_placed(line.points, back), line.closed) for line in walls]
        for walls in cuts_of(placed, triangles, view, stroke)
    ]


def add_cuts(
    source: bpy.types.Object,
    cuts: Sequence[Sequence[Line]],
    start: numpy.ndarray,
    *,
    around: bool = False,
    mirrored: bool = True,
) -> bool:
    # cuts: the ones through all the walls of one thing together. start: where the stroke began,
    # which tells the side of a mirror that is repeated. Whether there is any cut.
    on, found = mirrors_on(source), []
    for walls in cuts:
        # Most of what is cut out is on the side that is kept.
        kept = walls[0].points.mean(axis=0) if around else start
        sides = [replace(plane, side=1 if kept[plane.axis] >= plane.place else -1) for plane in on]
        parts = [
            Drawn(cut.points, cut.closed, cut=True, around=around, behind=at > 0)
            for at, cut in enumerate(walls)
        ]
        parts = [part for cut in parts for part in _on_one_side(cut, sides, mirrored)]
        found += _led([_where_kept(part, on) for part in parts])
    store_lines(source, [*read_lines(source), *found])
    return bool(found)


def mirrors_of_quads(source: bpy.types.Object) -> tuple[Plane, ...]:
    # Of the mirrors that are on, the ones the quads are made with: parts take one at most.
    on = mirrors_on(source)
    return on[:1] if any(line.cut for line in source.wf_create_retopology.lines) else on


def cuts_in_engine(source: bpy.types.Object, to_local: Matrix, on: Sequence[Plane]) -> list[Cut]:
    to_engine, found = to_local.inverted(), []
    for walls in walls_of([line for line in read_lines(source) if line.cut]):
        # The mirror may be on since after it was drawn.
        parts = [part for cut in walls for part in _on_one_side(cut, on, mirrored=False)]
        for copy in _copies(_led(parts), on):
            # What runs along a mirror has no other side.
            alone = any(plane not in copy.mirrors and not _is_along(copy, plane) for plane in on)
            line = Line(_placed(copy.points, to_engine), copy.closed)
            found.append(Cut(line, alone, copy.around, copy.behind))
    return found


def _copies(walls: list[Drawn], on: Sequence[Plane]) -> list[Drawn]:
    # The cuts through all the walls of one thing, and then on the other side of every mirror that
    # was turned off since.
    sides = [walls]
    for plane in dict.fromkeys(plane for cut in walls for plane in cut.mirrors):
        if plane not in on:
            sides = [_led(side) for walls in sides for side in _repeated(walls, plane)]
    return [cut for side in sides for cut in side]


def _repeated(walls: Sequence[Drawn], plane: Plane) -> list[list[Drawn]]:
    copies = [
        [replace(cut, points=copy.points, closed=copy.closed) for copy in repeated(cut, plane)]
        for cut in walls
    ]
    return [[cut for cut in side if cut is not None] for side in zip_longest(*copies)]


def _led(walls: list[Drawn]) -> list[Drawn]:
    # The first one is behind no other, whatever was before it.
    return [replace(cut, behind=cut.behind and at > 0) for at, cut in enumerate(walls)]


def _on_one_side(cut: Drawn, planes: Sequence[Plane], mirrored: bool) -> list[Drawn]:
    parts = [cut]
    for plane in planes:
        parts = [side for part in parts for side in _beside(part, plane, mirrored)]
    return parts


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


def _where_kept(cut: Drawn, on: Sequence[Plane]) -> Drawn:
    # On the sides of the mirrors that are kept, where the mesh that was cut is the one on screen.
    points = cut.points
    for plane in on:
        if any(mirror.axis == plane.axis and mirror.side != plane.side for mirror in cut.mirrors):
            # It turns the other way, so that its inside stays on the same hand.
            points = reflected(points, plane)[::-1]
    return replace(cut, points=points)


def _is_along(cut: Drawn, plane: Plane) -> bool:
    if cut.around:
        return False
    away = cut.points[:, plane.axis] - plane.place
    return bool(
        numpy.abs(away).max() < _ALONG * cut.length and abs(away.mean()) < _MEAN * cut.length
    )


def _placed(points: numpy.ndarray, matrix: Matrix) -> numpy.ndarray:
    whole = numpy.array(matrix)
    return points @ whole[:3, :3].T + whole[:3, 3]
