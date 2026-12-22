from types import SimpleNamespace

import bpy
import pytest

import wf_create
from wf_create.ui import mirror_line


def viewport(tab: str = "WorkFlow", sidebar: bool = True) -> SimpleNamespace:
    redraws = []
    return SimpleNamespace(
        type="VIEW_3D",
        spaces=SimpleNamespace(active=SimpleNamespace(show_region_ui=sidebar)),
        regions=[
            SimpleNamespace(type="WINDOW"),
            SimpleNamespace(type="UI", active_panel_category=tab),
        ],
        as_pointer=lambda: 1,
        tag_redraw=lambda: redraws.append(True),
        redraws=redraws,
    )


@pytest.mark.parametrize(
    ("tab", "sidebar", "expected"),
    [("WorkFlow", True, True), ("Item", True, False), ("WorkFlow", False, False)],
)
def test_the_line_shows_only_beside_its_own_panel(tab, sidebar, expected):
    assert mirror_line.panel_is_open(viewport(tab, sidebar)) is expected


@pytest.mark.usefixtures("registered")
def test_the_line_can_be_hidden_and_shows_by_default():
    settings = bpy.context.window_manager.wf_create

    assert settings.show_mirror
    settings.show_mirror = False
    assert not settings.show_mirror
    settings.property_unset("show_mirror")


def test_leaving_the_tab_redraws_the_view_once():
    views = mirror_line.Views()
    area = viewport()
    views.drawn(area)
    views.refresh([area])
    assert not area.redraws

    area.regions[1].active_panel_category = "Item"
    views.refresh([area])
    assert area.redraws == [True]

    views.drawn(area)
    views.refresh([area])
    assert area.redraws == [True]


def test_the_timer_that_follows_the_tab_goes_away_with_the_add_on():
    wf_create.register()
    assert bpy.app.timers.is_registered(mirror_line.follow_the_tab)

    wf_create.unregister()
    assert not bpy.app.timers.is_registered(mirror_line.follow_the_tab)
