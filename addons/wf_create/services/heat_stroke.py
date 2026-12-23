# One stroke of a brush over the heat map: it paints on the mesh on screen while it goes, and in
# the end leaves the same paint on the original and on its quads.
import random
from collections.abc import Sequence

import bpy
import numpy
from mathutils import Matrix

from ..core.mirror import Plane
from .heat_paint import (
    Canvas,
    Dab,
    Ground,
    HeatAt,
    erase_paint,
    painted_heat,
    read_paint,
    reflections,
    surroundings,
    unpainted,
    write_paint,
)
from .retopology import in_the_engine, own_result

_LARGEST_MARK = 2**31 - 1


class Stroke:
    def __init__(
        self, ground: Ground, paint: numpy.ndarray, automatic: HeatAt, planes: Sequence[Plane]
    ) -> None:
        self._canvas = Canvas(ground, paint.copy())
        self._automatic = automatic
        self._planes = planes
        self._dabs: list[Dab] = []

    @property
    def paint(self) -> numpy.ndarray:
        return self._canvas.paint

    def bring(self, dab: Dab, heat: float | None) -> None:
        # To an even heat, or without one to the heat around the brush.
        reached = dab.to(heat) if heat is not None else self._like_around(dab)
        if reached is None:
            return
        for each in reflections(reached, self._planes):
            self._canvas.apply(each)
            self._dabs.append(each)

    def painted_on(self, mesh: bpy.types.Mesh, to_local: Matrix) -> numpy.ndarray:
        # The same stroke on the vertices of another mesh that lies in the same place.
        before = read_paint(mesh)
        paint = unpainted(len(mesh.vertices)) if before is None else before
        canvas = Canvas(Ground(*in_the_engine(mesh, to_local)), paint)
        for dab in self._dabs:
            canvas.apply(dab)
        return paint

    def _like_around(self, dab: Dab) -> Dab | None:
        def heat_at(chosen: numpy.ndarray) -> numpy.ndarray:
            return painted_heat(self._automatic(chosen), self.paint[chosen])

        return surroundings(self._canvas.ground, dab, heat_at)


def keep_stroke(
    stroke: Stroke, source: bpy.types.Object, shown: bpy.types.Object, to_local: Matrix
) -> None:
    for obj in _painted_objects(source):
        # With modifiers the mesh on screen is not the one that is saved.
        alike = obj == shown and len(obj.data.vertices) == len(stroke.paint)
        paint = stroke.paint if alike else stroke.painted_on(obj.data, to_local)
        write_paint(obj.data, paint)
    source.wf_create_retopology.paint_mark = random.randint(1, _LARGEST_MARK)


def erase_strokes(source: bpy.types.Object) -> None:
    for obj in _painted_objects(source):
        erase_paint(obj.data)
    source.wf_create_retopology.paint_mark = 0


def _painted_objects(source: bpy.types.Object) -> list[bpy.types.Object]:
    result = own_result(source)
    return [source] if result is None else [source, result]
