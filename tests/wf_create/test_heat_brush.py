from types import SimpleNamespace

import bpy
import numpy
import pytest
from mathutils import Matrix
from test_heat_reader import painted, read, show  # noqa: F401 - `painted` is a fixture

from wf_create import heat_brush, heat_reader
from wf_create.core.contract import HEAT_PAINT
from wf_create.services.heat_paint import read_paint

pytestmark = [
    pytest.mark.blender,
    pytest.mark.usefixtures("clean_scene", "registered", "painted"),
]

MIDDLE, BESIDE = (50, 50), (99, 99)


@pytest.fixture
def sheet() -> bpy.types.Object:
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=20, y_subdivisions=20, size=1)
    sheet = bpy.context.object
    show(sheet)
    read()
    return sheet


@pytest.fixture
def view():
    settings = bpy.context.window_manager.wf_create
    settings.brush_size, settings.brush_strength = 10, 100
    yield settings
    for name in ("brush_size", "brush_strength", "brush_mirror", "heat_brush"):
        settings.property_unset(name)
    heat_reader.end_stroke()
    heat_brush.put_away()


def from_above(monkeypatch, brush: str = "PAINT") -> SimpleNamespace:
    # A view straight down on two units of the scene, 100 pixels wide.
    monkeypatch.setattr(heat_brush, "brush_in_hand", lambda _: heat_brush.Brush[brush])
    return SimpleNamespace(
        selected_objects=bpy.context.selected_objects,
        evaluated_depsgraph_get=bpy.context.evaluated_depsgraph_get,
        window_manager=bpy.context.window_manager,
        region=SimpleNamespace(width=100, height=100),
        region_data=SimpleNamespace(
            is_perspective=False,
            view_perspective="ORTHO",
            view_matrix=Matrix.Translation((0, 0, -5)),
            view_distance=5.0,
            perspective_matrix=Matrix.Diagonal((1, 1, -0.1, 1)),
        ),
    )


def test_aim_reaches_the_area_under_the_brush_and_its_reflections(sheet, view, monkeypatch):
    sheet.wf_create_retopology.mirror = (True, False, False)
    context = from_above(monkeypatch)

    heat_brush.Hand(context).aim(context, (60, 50), fewer=True)

    aim = heat_brush.aim()
    assert [dab.centre[0] for dab in aim.dabs] == pytest.approx([0.2, -0.2], abs=1e-3)
    # Ten pixels are a fifth of a unit.
    assert aim.dabs[0].radius == pytest.approx(0.2, abs=1e-3)
    assert aim.dabs[0].heat == 0
    assert not aim.painting


def test_each_stroke_follows_the_mirror_button_of_the_moment_it_is_painted(
    sheet, view, monkeypatch
):
    sheet.wf_create_retopology.mirror = (True, False, False)
    context = from_above(monkeypatch)

    def stroke(place: tuple[int, int]) -> None:
        hand = heat_brush.Hand(context)
        hand.paint(context, [place], fewer=False, pressure=1.0)
        assert hand.keep(context)

    stroke((60, 65))
    view.brush_mirror = False
    stroke((60, 35))
    sheet.wf_create_retopology.mirror = (False, False, False)

    places = numpy.array([vertex.co[:2] for vertex in sheet.data.vertices])
    covered = places[read_paint(sheet.data)[:, 0] > 0]
    above, below = covered[covered[:, 1] > 0], covered[covered[:, 1] < 0]
    assert above[:, 0].min() == pytest.approx(-above[:, 0].max())
    assert len(below)
    assert below[:, 0].min() >= 0


def test_aim_beside_the_mesh_reaches_nothing(sheet, view, monkeypatch):
    context = from_above(monkeypatch)

    heat_brush.Hand(context).aim(context, BESIDE, fewer=False)

    assert heat_brush.aim().dabs == ()


def test_paint_shows_on_screen_and_is_kept_only_in_the_end(sheet, view, monkeypatch):
    context = from_above(monkeypatch)
    hand = heat_brush.Hand(context)

    hand.paint(context, [MIDDLE], fewer=False, pressure=1.0)

    assert read_paint(sheet.data) is None
    assert hand.keep(context)
    assert read_paint(sheet.data).max() > 0.4
    assert sheet.wf_create_retopology.paint_mark


def test_keep_after_a_stroke_beside_the_mesh_leaves_no_mark(sheet, view, monkeypatch):
    context = from_above(monkeypatch)
    hand = heat_brush.Hand(context)

    hand.paint(context, [BESIDE], fewer=False, pressure=1.0)

    assert not hand.keep(context)
    assert HEAT_PAINT not in sheet.data.attributes
    assert sheet.wf_create_retopology.paint_mark == 0


def test_blend_brings_the_heat_around_the_brush(sheet, view, monkeypatch):
    context = from_above(monkeypatch, "BLEND")
    hand = heat_brush.Hand(context)

    hand.aim(context, MIDDLE, fewer=False)

    # The map of the test is equally hot everywhere.
    levels = heat_reader.shown(heat_brush.aim().key).levels
    assert heat_brush.aim().dabs[0].heat == pytest.approx(numpy.full(16, levels[0, 0]))


def test_hand_waits_for_the_map(sheet, view, monkeypatch):
    heat_reader.forget(sheet)

    with pytest.raises(ValueError, match="still being read"):
        heat_brush.Hand(from_above(monkeypatch))
