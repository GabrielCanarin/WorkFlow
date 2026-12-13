# Keeps the panel fresh while the background downloads run: a timer tags the 3D viewport UI region.
import bpy

from . import state

INTERVAL_SECONDS = 1.0


def _windows() -> list[bpy.types.Window]:
    return list(bpy.context.window_manager.windows)


def redraw_all() -> None:
    for window in _windows():
        if window.screen is None:
            continue
        for area in window.screen.areas:
            if area.type != "VIEW_3D":
                continue
            for region in area.regions:
                if region.type == "UI":
                    region.tag_redraw()


def tick() -> float:
    if state.background is not None and state.background.alive():
        redraw_all()
    return INTERVAL_SECONDS


def register() -> None:
    if not bpy.app.timers.is_registered(tick):
        bpy.app.timers.register(tick, first_interval=INTERVAL_SECONDS, persistent=True)


def unregister() -> None:
    if bpy.app.timers.is_registered(tick):
        bpy.app.timers.unregister(tick)
