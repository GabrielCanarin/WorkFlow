from types import SimpleNamespace

import bpy
import pytest
from mathutils import Matrix
from test_crease_reader import creases, flag, read, tasks  # noqa: F401 - fixtures
from test_paint_heat import looking_at

from wf_create import crease_eraser
from wf_create.on_screen import eraser_in_hand, pen_in_hand
from wf_create.operators.aim_crease_eraser import WF_CREATE_OT_aim_crease_eraser
from wf_create.operators.drop_brush import WF_CREATE_OT_drop_brush
from wf_create.operators.erase_crease import WF_CREATE_OT_erase_crease

pytestmark = [pytest.mark.blender, pytest.mark.usefixtures("clean_scene", "registered")]


@pytest.fixture
def view():
    settings = bpy.context.window_manager.wf_create
    settings.retopology_tab = "SETTINGS"
    yield settings
    for name in ("retopology_tab", "crease_eraser", "show_creases"):
        settings.property_unset(name)
    crease_eraser.put_away()


@pytest.fixture
def above(flag, tasks) -> SimpleNamespace:  # noqa: F811
    # A view straight down, 1000 pixels wide: a pixel is 1/250 of the scene and the flag, 2 by 1,
    # starts in the middle. The creases of the reader are at the heights 0.5 and 0.9.
    read(flag)
    return SimpleNamespace(
        selected_objects=[flag],
        evaluated_depsgraph_get=bpy.context.evaluated_depsgraph_get,
        preferences=SimpleNamespace(system=SimpleNamespace(ui_scale=1.0)),
        region=SimpleNamespace(width=1000, height=1000),
        region_data=SimpleNamespace(
            is_perspective=False,
            view_perspective="ORTHO",
            view_matrix=Matrix.Translation((0, 0, -5)),
            view_distance=5.0,
            perspective_matrix=Matrix.Diagonal((0.5, 0.5, -0.1, 1)),
        ),
        area=SimpleNamespace(tag_redraw=lambda: None),
    )


def pixel(x: float, y: float) -> tuple[float, float]:
    return 500 + 250 * x, 500 + 250 * y


def event(x: float, y: float) -> SimpleNamespace:
    across, up = pixel(x, y)
    return SimpleNamespace(mouse_region_x=across, mouse_region_y=up)


def test_aim_tells_the_crease_under_the_mouse(above):
    assert crease_eraser.aim(above, pixel(1.5, 0.52))
    assert crease_eraser.aimed() == 0

    assert not crease_eraser.aim(above, pixel(1.6, 0.5))

    assert crease_eraser.aim(above, pixel(1.5, 0.7))
    assert crease_eraser.aimed() is None


def test_a_click_erases_the_crease_and_another_brings_it_back(flag, above):  # noqa: F811
    operator = SimpleNamespace()

    assert WF_CREATE_OT_erase_crease.invoke(operator, above, event(1.5, 0.9)) == {"FINISHED"}
    assert [crease.erased for crease in creases(flag)] == [False, True]

    assert WF_CREATE_OT_erase_crease.invoke(operator, above, event(1.5, 0.9)) == {"FINISHED"}
    assert [crease.erased for crease in creases(flag)] == [False, False]


def test_a_click_beside_the_creases_still_selects(flag, above):  # noqa: F811
    for place in ((1.5, 0.7), (-0.5, 0.5)):
        answer = WF_CREATE_OT_erase_crease.invoke(SimpleNamespace(), above, event(*place))
        assert answer == {"PASS_THROUGH"}

    assert not flag.wf_create_retopology.erased


def test_a_mesh_of_another_file_says_why_nothing_is_erased(above, monkeypatch):
    monkeypatch.setattr(crease_eraser, "can_be_painted", lambda _source: False)
    said = []
    operator = SimpleNamespace(report=lambda _kind, text: said.append(text))

    answer = WF_CREATE_OT_erase_crease.invoke(operator, above, event(1.5, 0.5))

    assert answer == {"CANCELLED"}
    assert "another file" in said[0]


def test_moving_the_mouse_redraws_only_when_the_crease_changes(above):
    redrawn = []
    above.area.tag_redraw = lambda: redrawn.append(1)

    for place in ((1.5, 0.5), (1.55, 0.5), (1.6, 0.5)):
        WF_CREATE_OT_aim_crease_eraser.invoke(SimpleNamespace(), above, event(*place))

    assert len(redrawn) == 1


def test_eraser_is_in_hand_as_soon_as_the_tab_opens(view):
    assert eraser_in_hand(looking_at())
    assert not pen_in_hand(looking_at())

    view.retopology_tab = "FLOW"

    assert not eraser_in_hand(looking_at())


@pytest.mark.parametrize("name", ["crease_eraser", "show_creases"])
def test_eraser_is_put_aside_when_it_is_off_or_the_creases_are_hidden(view, name):
    setattr(view, name, False)

    assert not eraser_in_hand(looking_at())


def test_drop_brush_puts_the_eraser_down(view):
    context = looking_at()
    context.window_manager = bpy.context.window_manager
    assert WF_CREATE_OT_drop_brush.poll(context)

    WF_CREATE_OT_drop_brush.execute(SimpleNamespace(), context)

    assert not view.crease_eraser


@pytest.mark.parametrize("action", ["aim_crease_eraser", "erase_crease"])
def test_eraser_shortcuts_are_off_outside_the_view(view, action):
    assert not getattr(bpy.ops.wf_create, action).poll()
