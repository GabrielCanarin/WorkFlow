import bpy
import pytest
from test_heat_view import window

from wf_create.on_screen import seam_is_wanted, tint_is_wanted

pytestmark = [pytest.mark.blender, pytest.mark.usefixtures("registered")]


@pytest.fixture
def view():
    settings = bpy.context.window_manager.wf_create
    yield settings
    buttons = "brush_mirror", "pen_mirror", "knife_mirror"
    for name in ("show_mirror", "retopology_tab", "flow_tool", *buttons):
        settings.property_unset(name)


def test_the_side_that_is_kept_is_tinted_only_beside_the_settings(view):
    assert tint_is_wanted(window())

    for tab in ("HEAT", "FLOW"):
        view.retopology_tab = tab
        assert not tint_is_wanted(window())


@pytest.mark.parametrize(
    ("tab", "tool", "button"),
    [
        ("HEAT", "DRAW", "brush_mirror"),
        ("FLOW", "DRAW", "pen_mirror"),
        ("FLOW", "CUT", "knife_mirror"),
    ],
)
def test_the_middle_shows_over_the_strokes_only_while_they_are_repeated(view, tab, tool, button):
    view.retopology_tab, view.flow_tool = tab, tool
    assert seam_is_wanted(window())

    setattr(view, button, False)
    assert not seam_is_wanted(window())

    view.retopology_tab = "SETTINGS"
    assert seam_is_wanted(window())


def test_the_middle_shows_with_no_tool_of_the_flow_in_hand(view):
    view.retopology_tab, view.flow_tool = "FLOW", "NONE"
    view.pen_mirror = view.knife_mirror = False

    assert seam_is_wanted(window())


@pytest.mark.parametrize(("tab", "overlays"), [("Item", True), ("WorkFlow", False)])
def test_the_mirror_leaves_with_its_panel_and_with_the_overlays(view, tab, overlays):
    assert not seam_is_wanted(window(tab, overlays))
    assert not tint_is_wanted(window(tab, overlays))


def test_the_eye_hides_the_mirror(view):
    view.show_mirror = False

    assert not seam_is_wanted(window())
    assert not tint_is_wanted(window())
