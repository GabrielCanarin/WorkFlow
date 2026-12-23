from types import SimpleNamespace

import bpy
import pytest

import wf_create
from wf_create.ui import mirror_view

pytestmark = pytest.mark.blender


def viewport(tab: str = "WorkFlow", sidebar: bool = True, width: int = 280) -> SimpleNamespace:
    redraws = []
    return SimpleNamespace(
        type="VIEW_3D",
        spaces=SimpleNamespace(active=SimpleNamespace(show_region_ui=sidebar)),
        regions=[
            SimpleNamespace(type="WINDOW"),
            SimpleNamespace(type="UI", active_panel_category=tab, width=width),
        ],
        as_pointer=lambda: 1,
        tag_redraw=lambda: redraws.append(True),
        redraws=redraws,
    )


@pytest.mark.parametrize(
    ("tab", "sidebar", "expected"),
    [("WorkFlow", True, True), ("Item", True, False), ("WorkFlow", False, False)],
)
def test_the_tint_shows_only_beside_its_own_panel(tab, sidebar, expected):
    assert mirror_view.panel_is_open(viewport(tab, sidebar), 1.0) is expected


@pytest.mark.usefixtures("registered")
def test_the_tint_can_be_hidden_and_shows_by_default():
    settings = bpy.context.window_manager.wf_create

    assert settings.show_mirror
    settings.show_mirror = False
    assert not settings.show_mirror
    settings.property_unset("show_mirror")


@pytest.mark.parametrize(
    ("width", "scale", "expected"),
    [(26, 1.0, False), (52, 2.0, False), (90, 1.0, True), (180, 2.0, True)],
)
def test_the_tint_goes_when_a_click_on_the_tab_folds_the_sidebar(width, scale, expected):
    # Only the names of the tabs are left, and Blender still calls this one the active one.
    assert mirror_view.panel_is_open(viewport(width=width), scale) is expected


def test_leaving_the_tab_redraws_the_view_once():
    views = mirror_view.Views()
    area = viewport()
    views.drawn(area, 1.0)
    views.refresh([area], 1.0)
    assert not area.redraws

    area.regions[1].active_panel_category = "Item"
    views.refresh([area], 1.0)
    assert area.redraws == [True]

    views.drawn(area, 1.0)
    views.refresh([area], 1.0)
    assert area.redraws == [True]


def test_the_timer_that_follows_the_tab_goes_away_with_the_add_on():
    wf_create.register()
    assert bpy.app.timers.is_registered(mirror_view.follow_the_tab)

    wf_create.unregister()
    assert not bpy.app.timers.is_registered(mirror_view.follow_the_tab)


@pytest.mark.parametrize(
    ("colors", "expected"),
    [
        ([(1, 0.2, 0.3)], (1, 0.2, 0.3)),
        ([(1, 0, 0), (0, 1, 0)], (1, 1, 0)),
        ([(0, 0.5, 0), (0, 0, 0.5)], (0, 0.5, 0.5)),
    ],
)
def test_the_tint_mixes_the_colors_of_the_axes_without_getting_darker(colors, expected):
    assert mirror_view.mixed(colors) == pytest.approx(expected)
