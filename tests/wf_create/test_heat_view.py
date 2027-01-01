from types import SimpleNamespace

import bpy
import pytest
from test_mirror_view import viewport

from wf_create.on_screen import heat_is_wanted

pytestmark = [pytest.mark.blender, pytest.mark.usefixtures("registered")]


@pytest.fixture
def view():
    settings = bpy.context.window_manager.wf_create
    settings.retopology_tab = "HEAT"
    yield settings
    settings.property_unset("show_heat")
    settings.property_unset("retopology_tab")


def window(tab: str = "WorkFlow", overlays: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        window_manager=bpy.context.window_manager,
        space_data=SimpleNamespace(overlay=SimpleNamespace(show_overlays=overlays)),
        area=viewport(tab),
        preferences=SimpleNamespace(system=SimpleNamespace(ui_scale=1.0)),
    )


def test_the_map_waits_for_its_tab(view):
    assert heat_is_wanted(window())

    view.property_unset("retopology_tab")

    assert view.retopology_tab == "SETTINGS"
    assert not heat_is_wanted(window())


@pytest.mark.parametrize(("tab", "overlays"), [("Item", True), ("WorkFlow", False)])
def test_the_map_leaves_with_its_panel_and_with_the_overlays(view, tab, overlays):
    assert not heat_is_wanted(window(tab, overlays))


def test_the_eye_hides_the_map(view):
    view.show_heat = False

    assert not heat_is_wanted(window())
