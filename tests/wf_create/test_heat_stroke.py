import bpy
import numpy
import pytest
from mathutils import Matrix

from wf_create.core.mirror import Plane
from wf_create.services.heat_paint import Dab, Ground, painted_heat, read_paint, unpainted
from wf_create.services.heat_stroke import Stroke, erase_strokes, keep_stroke
from wf_create.services.retopology import in_the_engine

pytestmark = [pytest.mark.blender, pytest.mark.usefixtures("clean_scene", "registered")]


def add_sheet(name: str, side: int = 21) -> bpy.types.Object:
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=side, y_subdivisions=side, size=1)
    bpy.context.object.name = name
    return bpy.context.object


def add_quads(source: bpy.types.Object) -> bpy.types.Object:
    quads = add_sheet("Quads", 20)
    quads.wf_create_retopology.source = source
    source.wf_create_retopology.result = quads
    return quads


def stroke_on(obj: bpy.types.Object, heat: float = 0.0, planes: tuple = ()) -> Stroke:
    ground = Ground(*in_the_engine(obj.data, Matrix()))
    automatic = numpy.full(len(obj.data.vertices), heat)
    paint = unpainted(len(automatic))
    return Stroke(ground, paint, lambda chosen: automatic[chosen], planes)


def dab(x: float = 0.25, y: float = 0.25) -> Dab:
    return Dab(numpy.array((x, y, 0.0)), numpy.array((0.0, 0.0, 1.0)), 0.2, 1.0)


def heat_at(obj: bpy.types.Object, x: float, y: float) -> float:
    # Over a map that is cold everywhere.
    nearest = min(obj.data.vertices, key=lambda vertex: abs(vertex.co.x - x) + abs(vertex.co.y - y))
    return read_paint(obj.data)[nearest.index][1]


def test_keep_stroke_paints_the_original_and_its_quads():
    source = add_sheet("Sheet")
    quads = add_quads(source)
    stroke = stroke_on(source)

    stroke.bring(dab(), 1.0)
    keep_stroke(stroke, source, source, Matrix())

    assert source.wf_create_retopology.paint_mark
    for obj in (source, quads):
        assert heat_at(obj, 0.25, 0.25) > 0.8
        assert heat_at(obj, -0.25, 0.25) == 0


def test_keep_stroke_under_modifiers_paints_the_mesh_that_is_saved():
    source = add_sheet("Sheet")
    source.modifiers.new("Smooth", "SUBSURF").levels = 1
    shown = source.evaluated_get(bpy.context.evaluated_depsgraph_get())
    stroke = stroke_on(shown)

    stroke.bring(dab(), 1.0)
    keep_stroke(stroke, source, source, Matrix())

    assert heat_at(source, 0.25, 0.25) > 0.8


def test_bring_reflects_every_touch_on_the_mirror():
    source = add_sheet("Sheet")
    stroke = stroke_on(source, planes=(Plane(0, 0.0, 1), Plane(1, 0.0, 1)))

    stroke.bring(dab(), 1.0)
    keep_stroke(stroke, source, source, Matrix())

    for x, y in ((0.25, 0.25), (-0.25, 0.25), (0.25, -0.25), (-0.25, -0.25)):
        assert heat_at(source, x, y) > 0.8


def test_bring_without_a_heat_makes_a_place_like_what_is_around_it():
    source = add_sheet("Sheet")
    stroke = stroke_on(source, heat=0.3)
    stroke.bring(dab(), 1.0)

    wide = Dab(dab().centre, dab().facing, 0.3, 1.0)
    for _ in range(3):
        stroke.bring(wide, None)

    heat = painted_heat(numpy.full(len(stroke.paint), 0.3), stroke.paint)
    assert heat.max() < 0.35


def test_erase_strokes_goes_back_to_the_automatic_map():
    source = add_sheet("Sheet")
    quads = add_quads(source)
    stroke = stroke_on(source)
    stroke.bring(dab(), 1.0)
    keep_stroke(stroke, source, source, Matrix())

    erase_strokes(source)

    assert source.wf_create_retopology.paint_mark == 0
    assert read_paint(source.data) is None
    assert read_paint(quads.data) is None
