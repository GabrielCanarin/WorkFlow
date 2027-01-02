import math
from types import SimpleNamespace

import bpy
import pytest
from test_flow_pen import (  # noqa: F401 - fixtures
    above,
    clicking,
    draw,
    event,
    pressed,
    sheet,
    view,
)
from test_paint_heat import looking_at

from wf_create.core.pen import FlowTool
from wf_create.flow_knife import Knife, picked_tool
from wf_create.flow_pen import Pen, sight
from wf_create.on_screen import flow_tool_in_hand
from wf_create.operators.draw_flow_line import WF_CREATE_OT_draw_flow_line
from wf_create.services.flow_lines import read_lines

pytestmark = [pytest.mark.blender, pytest.mark.usefixtures("clean_scene", "registered")]


@pytest.fixture
def cutting(view, above) -> SimpleNamespace:  # noqa: F811 - the fixtures of the pen
    view.flow_tool = "CUT"
    return above


def cut(context: SimpleNamespace, *mouse: tuple[float, float]) -> bool:
    knife = Knife(context)
    assert knife.start(context, mouse[0])
    for place in mouse[1:]:
        knife.draw(context, place)
    return knife.finish(context, mouse[-1])


def ring(radius: float = 100) -> list[tuple[float, float]]:
    turns = [math.tau * share / 40 for share in range(41)]
    return [(500 + radius * math.cos(turn), 500 + radius * math.sin(turn)) for turn in turns]


def test_a_cut_across_goes_from_edge_to_edge(sheet, cutting):  # noqa: F811
    assert cut(cutting, (200, 560), (500, 560), (800, 560))

    (line,) = read_lines(sheet)
    assert line.cut
    assert not line.around
    assert sorted(line.points[[0, -1], 0].tolist()) == pytest.approx([-0.5, 0.5], abs=0.01)
    assert line.points[:, 1] == pytest.approx(0.12, abs=0.01)


def test_a_cut_that_comes_back_to_its_start_goes_around_a_place(sheet, cutting):  # noqa: F811
    assert cut(cutting, *ring())

    (line,) = read_lines(sheet)
    assert line.cut
    assert line.around
    assert line.closed


def test_a_cut_may_start_far_beside_the_mesh(cutting):
    assert Knife(cutting).start(cutting, (110, 500))
    assert not Knife(cutting).start(cutting, (20, 500))


def test_a_cut_follows_the_mirror_button_of_the_knife(sheet, cutting, view):  # noqa: F811
    sheet.wf_create_retopology.mirror = (True, False, False)
    upright = (620, 200), (620, 500), (620, 800)

    cut(cutting, *upright)
    view.pen_mirror = False
    cut(cutting, *upright)
    view.knife_mirror = False
    cut(cutting, *upright)

    assert [len(line.mirrors) for line in read_lines(sheet)] == [1, 1, 0]


@pytest.mark.parametrize(("tool", "left"), [(Knife, [False]), (Pen, [True])])
def test_each_tool_erases_only_what_it_made(sheet, cutting, tool, left):  # noqa: F811
    cut(cutting, (200, 500), (800, 500))
    draw(cutting, (300, 500), (600, 500))

    assert tool(cutting).erase(cutting, (400, 500))
    assert not tool(cutting).erase(cutting, (400, 500))

    assert [line.cut for line in read_lines(sheet)] == left


@pytest.mark.parametrize("cuts", [True, False])
def test_erase_flow_lines_leaves_what_the_other_tool_made(sheet, cutting, cuts):  # noqa: F811
    cut(cutting, (200, 500), (800, 500))
    draw(cutting, (300, 400), (600, 400))

    assert bpy.ops.wf_create.erase_flow_lines(cuts=cuts) == {"FINISHED"}

    assert [line.cut for line in read_lines(sheet)] == [not cuts]


def test_erase_flow_lines_without_a_cut_takes_nothing(sheet, cutting):  # noqa: F811
    draw(cutting, (300, 400), (600, 400))

    assert bpy.ops.wf_create.erase_flow_lines(cuts=True) == {"CANCELLED"}

    assert len(read_lines(sheet)) == 1


def test_a_line_that_ends_beside_a_cut_does_not_reach_for_it(sheet, cutting):  # noqa: F811
    cut(cutting, (200, 500), (800, 500))

    draw(cutting, (500, 300), (500, 490))

    line = next(line for line in read_lines(sheet) if not line.cut)
    assert line.points[:, 1].max() == pytest.approx(-0.02, abs=0.005)


def test_a_click_cuts_nothing(sheet, cutting):  # noqa: F811
    assert not cut(cutting, (500, 500), (502, 500))

    assert read_lines(sheet) == []


def test_the_knife_shows_its_stroke(cutting):
    knife = Knife(cutting)
    knife.start(cutting, (200, 500))

    knife.draw(cutting, (400, 500))

    assert len(sight().stroke) > 10
    assert not sight().closing


def test_picked_tool_is_the_one_of_the_panel(cutting, view):  # noqa: F811
    assert isinstance(picked_tool(cutting), Knife)

    view.flow_tool = "DRAW"

    assert isinstance(picked_tool(cutting), Pen)


def test_dragging_with_the_knife_leaves_a_cut(sheet, clicking, view):  # noqa: F811
    view.flow_tool = "CUT"
    operator, answer, _ = pressed(clicking, (200, 500))
    assert answer == {"RUNNING_MODAL"}
    WF_CREATE_OT_draw_flow_line.modal(operator, clicking, event((800, 500)))

    up = event((800, 500), "LEFTMOUSE", value="RELEASE")
    WF_CREATE_OT_draw_flow_line.modal(operator, clicking, up)

    assert [line.cut for line in read_lines(sheet)] == [True]


def test_dragging_over_a_mesh_with_nothing_on_the_kept_side_says_why(sheet, clicking, view):  # noqa: F811
    view.flow_tool = "CUT"
    settings = sheet.wf_create_retopology
    settings.mirror, settings.mirror_at = (True, False, False), (5, 0, 0)
    operator, _, said = pressed(clicking, (200, 500))
    WF_CREATE_OT_draw_flow_line.modal(operator, clicking, event((800, 500)))

    up = event((800, 500), "LEFTMOUSE", value="RELEASE")
    answer = WF_CREATE_OT_draw_flow_line.modal(operator, clicking, up)

    assert answer == {"CANCELLED"}
    assert said == ["The mesh has nothing on the side of X to mirror."]
    assert read_lines(sheet) == []


def test_dragging_with_shift_erases_a_cut(sheet, clicking, view):  # noqa: F811
    view.flow_tool = "CUT"
    cut(clicking, (200, 500), (800, 500))

    operator, _, _ = pressed(clicking, (400, 500), shift=True)
    up = event((400, 500), "LEFTMOUSE", value="RELEASE", shift=True)
    WF_CREATE_OT_draw_flow_line.modal(operator, clicking, up)

    assert read_lines(sheet) == []


def test_pick_flow_tool_takes_one_and_puts_it_down_again(view):  # noqa: F811
    pick = bpy.ops.wf_create.pick_flow_tool

    picked = []
    for tool in ("CUT", "CUT", "DRAW"):
        assert pick(tool=tool) == {"FINISHED"}
        picked.append(view.flow_tool)

    assert picked == ["CUT", "NONE", "DRAW"]


def test_the_knife_is_in_hand_only_in_its_tab(view):  # noqa: F811

    view.flow_tool = "CUT"
    assert flow_tool_in_hand(looking_at()) is FlowTool.CUT

    view.retopology_tab = "HEAT"

    assert flow_tool_in_hand(looking_at()) is FlowTool.NONE
