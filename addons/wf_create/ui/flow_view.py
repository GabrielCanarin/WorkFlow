# The lines drawn over the model for the edges to follow, their reflections fainter, and the pen
# with the line it is making.
import math
from collections.abc import Sequence
from itertools import pairwise

import bpy
import gpu
import numpy
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector

from .. import flow_pen
from ..core.heat import Brush
from ..on_screen import lines_are_wanted, pen_in_hand
from ..selection import selected_source
from ..services.flow_lines import shown_lines
from .brush_cursor import draw_badge

_LINE, _NEW = (0.30, 1.0, 0.62), (1.0, 1.0, 1.0)
_ERASED, _DARK = (1.0, 0.30, 0.26), (0.0, 0.0, 0.0)
_REFLECTED = 0.5
# In pixels.
_WIDTH, _EDGE, _PEN, _DOT = 3.0, 5.5, 3.5, 6.0
# How far in front of the mesh, so that it does not cut the lines that lie on it.
_CLOSER = 5.0
_handles: list[object] = []


def draw_lines() -> None:
    context = bpy.context
    if context.mode != "OBJECT" or not lines_are_wanted(context):
        return
    try:
        source = selected_source(context)
    except ValueError:
        return
    sight = flow_pen.sight() if pen_in_hand(context) else None
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("LESS_EQUAL")
    # The dark edge would hide parts of the line it belongs to.
    gpu.state.depth_mask_set(False)
    scale = context.preferences.system.ui_scale
    with gpu.matrix.push_pop():
        gpu.matrix.load_matrix(_nearer(scale) @ gpu.matrix.get_model_view_matrix())
        gpu.matrix.multiply_matrix(source.matrix_world)
        lines = shown_lines(source)
        drawn = len(source.wf_create_retopology.lines)
        # The drawn ones come first in the list and last on the screen, over their reflections.
        for place in reversed(range(len(lines))):
            number, line = lines[place]
            chosen = sight is not None and sight.chosen == number
            strength = 1.0 if place < drawn or chosen else _REFLECTED
            _draw(line.points, _ERASED if chosen else _LINE, strength, scale)
        if sight is not None:
            for piece in sight.drawn:
                _draw(piece, _LINE if sight.closing else _NEW, 1.0, scale)
            if sight.landing is not None:
                _dot(sight.landing, scale)
    gpu.state.depth_mask_set(True)
    gpu.state.depth_test_set("NONE")
    gpu.state.blend_set("NONE")


def draw_pen(mouse: tuple[int, int]) -> None:
    context = bpy.context
    if not pen_in_hand(context):
        flow_pen.put_away()
        return
    sight = flow_pen.sight()
    if sight is None:
        return
    scale = context.preferences.system.ui_scale
    gpu.state.blend_set("ALPHA")
    if sight.erasing:
        draw_badge(mouse, scale, Brush.PAINT, fewer=True)
    elif sight.mouse is not None:
        # The callback gets the mouse in the window and the pen is in the view.
        pen = tuple(
            here + there - other
            for here, there, other in zip(mouse, sight.pen, sight.mouse, strict=True)
        )
        _stroke([pen, mouse], (*_NEW, 0.5), scale)
        _stroke(_circle(pen, _PEN * scale), (*_NEW, 1.0), 1.5 * scale)
    else:
        _stroke(_circle(mouse, _PEN * scale), (*_NEW, 1.0), 1.5 * scale)
    gpu.state.blend_set("NONE")


def _nearer(scale: float) -> Matrix:
    # Towards the eye, so nothing moves on the screen.
    projection = gpu.matrix.get_projection_matrix()
    step = 2 * _CLOSER * scale / (projection[0][0] * gpu.state.viewport_get()[2])
    if projection[3][3]:
        return Matrix.Translation((0, 0, step))
    return Matrix.Diagonal((1 - step, 1 - step, 1 - step, 1))


def _circle(middle: Sequence[float], radius: float) -> list[tuple[float, float]]:
    turns = [math.tau * corner / 24 for corner in range(25)]
    return [
        (middle[0] + radius * math.cos(turn), middle[1] + radius * math.sin(turn)) for turn in turns
    ]


def _draw(
    points: numpy.ndarray, color: tuple[float, float, float], strength: float, scale: float
) -> None:
    places = points.astype(numpy.float32)
    _stroke(places, (*_DARK, 0.45 * strength), _EDGE * scale)
    _stroke(places, (*color, strength), _WIDTH * scale)


def _dot(place: numpy.ndarray, scale: float) -> None:
    # A round one, always facing the eye.
    middle = gpu.matrix.get_model_view_matrix() @ Vector(place)
    projection = gpu.matrix.get_projection_matrix()
    pixel = 2 / (projection[0][0] * gpu.state.viewport_get()[2])
    if not projection[3][3]:
        pixel *= -middle.z
    with gpu.matrix.push_pop():
        gpu.matrix.load_identity()
        for radius, color in ((_DOT + 1.5, _DARK), (_DOT, _LINE)):
            edge = [(x, y, middle.z) for x, y in _circle(middle, radius * scale * pixel)]
            corners = [corner for pair in pairwise(edge) for corner in (middle, *pair)]
            shader = gpu.shader.from_builtin("UNIFORM_COLOR")
            shader.uniform_float("color", (*color, 1.0))
            batch_for_shader(shader, "TRIS", {"pos": corners}).draw(shader)


def _stroke(points: Sequence, color: tuple[float, ...], width: float) -> None:
    shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    batch = batch_for_shader(shader, "LINE_STRIP", {"pos": points})
    shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
    shader.uniform_float("lineWidth", width)
    shader.uniform_float("color", color)
    batch.draw(shader)


def register() -> None:
    lines = bpy.types.SpaceView3D.draw_handler_add(draw_lines, (), "WINDOW", "POST_VIEW")
    pen = bpy.types.WindowManager.draw_cursor_add(draw_pen, (), "VIEW_3D", "WINDOW")
    _handles.extend((lines, pen))


def unregister() -> None:
    if _handles:
        lines, pen = _handles
        bpy.types.SpaceView3D.draw_handler_remove(lines, "WINDOW")
        bpy.types.WindowManager.draw_cursor_remove(pen)
        _handles.clear()
    flow_pen.put_away()
