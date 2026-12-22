# Compares the sides of the selected mesh once the Retopology panel shows it. Drawing may not change
# anything, so the panel only asks and a timer does it right after.
import contextlib

import bpy

from . import redraw
from .operators.generate_retopology import selected_source
from .services.retopology import measure_sides, needs_measuring, read_surface


def pending(source: bpy.types.Object) -> bool:
    if not needs_measuring(source):
        return False
    _ask()
    return True


def _ask() -> None:
    if not bpy.app.timers.is_registered(check):
        bpy.app.timers.register(check, first_interval=0)


def check() -> None:
    context = bpy.context
    with contextlib.suppress(ValueError):
        source = selected_source(context)
        if context.mode == "OBJECT" and source.is_editable and needs_measuring(source):
            measure_sides(source, read_surface(source, context.evaluated_depsgraph_get()))
            redraw.redraw_views()


def unregister() -> None:
    if bpy.app.timers.is_registered(check):
        bpy.app.timers.unregister(check)
