# The circle around the mouse that shows how far a brush of the heat map reaches.
import math

import bpy
import gpu
from gpu_extras.batch import batch_for_shader

from ..core.heat import Brush
from ..on_screen import brush_in_hand

_CORNERS = 64
# A dark line under a light one is seen over every colour of the map.
_LINES = ((3.5, (0.0, 0.0, 0.0, 0.35)), (1.5, (1.0, 1.0, 1.0, 0.95)))
_handles: list[object] = []


def draw_cursor(mouse: tuple[int, int]) -> None:
    context = bpy.context
    if brush_in_hand(context) is Brush.NONE:
        return
    reach = context.window_manager.wf_create.brush_size
    turns = [2 * math.pi * corner / _CORNERS for corner in range(_CORNERS + 1)]
    circle = [
        (mouse[0] + reach * math.cos(turn), mouse[1] + reach * math.sin(turn)) for turn in turns
    ]
    shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    batch = batch_for_shader(shader, "LINE_STRIP", {"pos": circle})
    gpu.state.blend_set("ALPHA")
    shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
    for width, color in _LINES:
        shader.uniform_float("lineWidth", width * context.preferences.system.ui_scale)
        shader.uniform_float("color", color)
        batch.draw(shader)
    gpu.state.blend_set("NONE")


def register() -> None:
    add = bpy.types.WindowManager.draw_cursor_add
    _handles.append(add(draw_cursor, (), "VIEW_3D", "WINDOW"))


def unregister() -> None:
    while _handles:
        bpy.types.WindowManager.draw_cursor_remove(_handles.pop())
