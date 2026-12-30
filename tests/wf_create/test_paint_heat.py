from types import SimpleNamespace

import bpy
import numpy
import pytest
from test_heat_view import window

from wf_create import completion, redraw, state
from wf_create.core.contract import HEAT_PAINT
from wf_create.core.heat import Brush
from wf_create.on_screen import brush_in_hand
from wf_create.services.heat_paint import write_paint

pytestmark = [pytest.mark.blender, pytest.mark.usefixtures("clean_scene", "registered")]


@pytest.fixture
def view():
    settings = bpy.context.window_manager.wf_create
    settings.retopology_tab = "HEAT"
    yield settings
    settings.property_unset("heat_brush")
    settings.property_unset("retopology_tab")


def looking_at(mode: str = "OBJECT", tab: str = "WorkFlow", meshes: int = 1) -> SimpleNamespace:
    context = window(tab)
    context.space_data.type = "VIEW_3D"
    context.mode = mode
    mesh = bpy.data.meshes.new("Sheet")
    context.selected_objects = [bpy.data.objects.new("Sheet", mesh) for _ in range(meshes)]
    return context


def test_pick_heat_brush_again_puts_it_down(view):
    assert bpy.ops.wf_create.pick_heat_brush(brush="PAINT") == {"FINISHED"}
    assert view.heat_brush == "PAINT"

    bpy.ops.wf_create.pick_heat_brush(brush="BLEND")
    assert view.heat_brush == "BLEND"

    bpy.ops.wf_create.pick_heat_brush(brush="BLEND")
    assert view.heat_brush == "NONE"


def test_brush_in_hand_is_the_picked_one_over_the_map(view):
    assert brush_in_hand(looking_at()) is Brush.NONE

    view.heat_brush = "BLEND"

    assert brush_in_hand(looking_at()) is Brush.BLEND


@pytest.mark.parametrize(
    "away",
    [{"mode": "SCULPT"}, {"tab": "Item"}, {"meshes": 0}, {"meshes": 2}],
)
def test_brush_in_hand_is_put_aside_where_there_is_no_map(view, away):
    view.heat_brush = "PAINT"

    assert brush_in_hand(looking_at(**away)) is Brush.NONE


def test_brush_in_hand_is_put_aside_while_the_quads_are_made(view, monkeypatch):
    view.heat_brush = "PAINT"
    # Also while the finished ones wait to take the place of the last ones.
    monkeypatch.setattr(state, "retopology_job", lambda: SimpleNamespace(running=False))
    monkeypatch.setattr(completion, "_follow_up", lambda _snapshot: None)

    assert brush_in_hand(looking_at()) is Brush.NONE


@pytest.mark.parametrize(
    "action",
    ["aim_heat_brush", "paint_heat", "drop_brush", "size_heat_brush"],
)
def test_brush_shortcuts_are_off_outside_the_view(view, action):
    view.heat_brush = "PAINT"

    assert not getattr(bpy.ops.wf_create, action).poll()


def test_erase_heat_paint_removes_everything_painted():
    bpy.ops.mesh.primitive_cube_add()
    cube = bpy.context.object
    assert not bpy.ops.wf_create.erase_heat_paint.poll()
    write_paint(cube.data, numpy.ones((8, 2)))

    assert bpy.ops.wf_create.erase_heat_paint() == {"FINISHED"}

    assert HEAT_PAINT not in cube.data.attributes
    assert cube.wf_create_retopology.paint_mark == 0


def test_erase_heat_paint_takes_it_off_the_screen(monkeypatch):
    redraws = []
    monkeypatch.setattr(redraw, "redraw_views", lambda: redraws.append(True))
    bpy.ops.mesh.primitive_cube_add()
    write_paint(bpy.context.object.data, numpy.ones((8, 2)))

    bpy.ops.wf_create.erase_heat_paint()

    assert redraws == [True]


def test_erase_heat_paint_needs_a_selected_mesh():
    assert not bpy.ops.wf_create.erase_heat_paint.poll()
