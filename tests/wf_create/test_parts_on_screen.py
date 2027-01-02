import bpy
import numpy
import pytest

from wf_create import parts_on_screen as on_screen
from wf_create import redraw, state
from wf_create.parts_on_screen import Parts, check, parts_on_screen
from wf_create.services.flow_cuts import add_cuts
from wf_create.services.flow_lines import clear_lines
from wf_create.services.polylines import Line

pytestmark = [pytest.mark.blender, pytest.mark.usefixtures("clean_scene", "registered")]


@pytest.fixture
def sheet(monkeypatch) -> bpy.types.Object:
    monkeypatch.setattr(redraw, "redraw_views", lambda: None)
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=20, y_subdivisions=20, size=2)
    return bpy.context.object


def cut(sheet: bpy.types.Object, along: float) -> None:
    line = Line(numpy.linspace((along, -1, 0), (along, 1, 0), 21))
    add_cuts(sheet, [[line]], line.points[0])


def shown(sheet: bpy.types.Object) -> Parts | None:
    # What the view gets, after the timer did what it is there for.
    evaluated = sheet.evaluated_get(bpy.context.evaluated_depsgraph_get())
    parts_on_screen(sheet, evaluated)
    while check() is not None:
        state.parts_job.join(20)
    evaluated = sheet.evaluated_get(bpy.context.evaluated_depsgraph_get())
    return parts_on_screen(sheet, evaluated)


def test_parts_on_screen_of_a_mesh_without_cuts_are_none(sheet):
    assert shown(sheet) is None
    assert not bpy.app.timers.is_registered(check)


def test_parts_on_screen_are_the_ones_the_cut_makes(sheet):
    cut(sheet, 0.33)

    parts = shown(sheet)

    assert sorted(numpy.unique(parts.shades)) == [0, 1]
    middles = parts.points[parts.triangles].mean(axis=1)[:, 0]
    assert middles[parts.shades == 0].max() < 0.33 < middles[parts.shades == 1].min()


def test_parts_on_screen_follow_a_new_cut(sheet):
    cut(sheet, 0.33)
    shown(sheet)
    cut(sheet, -0.45)

    assert len(numpy.unique(shown(sheet).shades)) == 3


def test_parts_on_screen_of_both_sides_of_a_mirror_have_one_shade(sheet):
    sheet.wf_create_retopology.mirror = (True, False, False)
    cut(sheet, 0.63)

    parts = shown(sheet)

    middles = parts.points[parts.triangles].mean(axis=1)[:, 0]
    assert (parts.shades[numpy.abs(middles) > 0.65] == 1).all()
    assert (parts.shades[numpy.abs(middles) < 0.6] == 0).all()


def test_parts_on_screen_wait_while_the_mesh_is_edited(sheet):
    cut(sheet, 0.33)
    bpy.ops.object.mode_set(mode="EDIT")

    assert check() is None

    bpy.ops.object.mode_set(mode="OBJECT")
    assert shown(sheet) is not None


def test_parts_on_screen_follow_another_mirror_that_is_turned_on(sheet):
    sheet.wf_create_retopology.mirror = (True, False, False)
    cut(sheet, 0.63)
    parts = shown(sheet)
    assert shown(sheet) is parts

    sheet.wf_create_retopology.mirror = (True, True, False)

    assert shown(sheet) is not parts


def test_parts_on_screen_are_gone_with_the_cuts(sheet):
    cut(sheet, 0.33)
    assert shown(sheet) is not None

    clear_lines(sheet, cuts=True)

    assert shown(sheet) is None


def test_parts_that_cannot_be_found_leave_the_mesh_without_a_tint(sheet, monkeypatch):
    def broken(*_):
        raise RuntimeError("no surface")

    cut(sheet, 0.33)
    monkeypatch.setattr(on_screen, "shown_parts", broken)

    parts = shown(sheet)

    assert not len(parts.triangles)
    assert not parts.shades.any()
