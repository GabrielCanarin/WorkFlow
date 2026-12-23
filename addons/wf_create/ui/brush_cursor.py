# The brush of the heat map in the view: the area it reaches, laid on the mesh in the colour it
# would paint, and a badge beside the mouse that tells more (+), fewer (-) or like around (=).
import bpy
import gpu

from .. import heat_brush
from ..core.heat import Brush
from ..on_screen import brush_in_hand
from .strokes import circle, fill, stroke

_FAINT, _WHITE = (1.0, 1.0, 1.0, 0.5), (1.0, 1.0, 1.0, 0.95)
_MORE, _FEWER, _ALIKE = (0.86, 0.22, 0.18, 1.0), (0.13, 0.33, 0.85, 1.0), (0.25, 0.25, 0.25, 1.0)
# In pixels: how far the badge is from the mouse, its radius and half the length of its strokes.
_BADGE, _RADIUS, _STROKE = 20.0, 9.0, 4.5
_handles: list[object] = []


def draw_cursor(mouse: tuple[int, int]) -> None:
    context = bpy.context
    brush = brush_in_hand(context)
    if brush is Brush.NONE:
        heat_brush.put_away()
        return
    aim = heat_brush.aim()
    scale = context.preferences.system.ui_scale
    gpu.state.blend_set("ALPHA")
    if aim is None or not aim.dabs:
        # Beside the mesh there is no area to show, only how large the brush is.
        stroke(circle(mouse, context.window_manager.wf_create.brush_size), 1.5 * scale, _FAINT)
    fewer = aim is not None and aim.fewer
    draw_badge(mouse, scale, brush, fewer)
    gpu.state.blend_set("NONE")


def draw_badge(mouse: tuple[int, int], scale: float, brush: Brush, fewer: bool) -> None:
    x, y = mouse[0] + _BADGE * scale, mouse[1] + _BADGE * scale
    color = _ALIKE if brush is Brush.BLEND else _FEWER if fewer else _MORE
    edge = circle((x, y), _RADIUS * scale)
    fill(edge, color)
    stroke(edge, 1.5 * scale, _WHITE)
    reach, apart = _STROKE * scale, 2.2 * scale if brush is Brush.BLEND else 0.0
    for height in {apart, -apart}:
        stroke([(x - reach, y + height), (x + reach, y + height)], 2 * scale, _WHITE)
    if brush is Brush.PAINT and not fewer:
        stroke([(x, y - reach), (x, y + reach)], 2 * scale, _WHITE)


def register() -> None:
    add = bpy.types.WindowManager.draw_cursor_add
    _handles.append(add(draw_cursor, (), "VIEW_3D", "WINDOW"))


def unregister() -> None:
    while _handles:
        bpy.types.WindowManager.draw_cursor_remove(_handles.pop())
    heat_brush.put_away()
