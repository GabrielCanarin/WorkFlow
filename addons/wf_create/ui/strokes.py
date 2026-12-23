# Lines, circles, discs and words that the plugin draws over the view.
import math
from collections.abc import Sequence

import blf
import bpy
import gpu
import numpy
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix

_CORNERS = 64
_DARK = (0.0, 0.0, 0.0)
# In pixels: a line that guides the quads, with its dark edge.
_WIDTH, _EDGE = 3.0, 5.5
# How far in front of the mesh, so that it does not cut the lines that lie on it.
_CLOSER = 5.0
_TEXT_SIZE = 12.0


def circle(middle: Sequence[float], radius: float) -> list[tuple[float, float]]:
    turns = [math.tau * corner / _CORNERS for corner in range(_CORNERS + 1)]
    return [
        (middle[0] + radius * math.cos(turn), middle[1] + radius * math.sin(turn)) for turn in turns
    ]


def stroke(places: Sequence[Sequence[float]], width: float, color: tuple[float, ...]) -> None:
    shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    batch = batch_for_shader(shader, "LINE_STRIP", {"pos": places})
    shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
    shader.uniform_float("lineWidth", width)
    shader.uniform_float("color", color)
    batch.draw(shader)


def fill(edge: Sequence[Sequence[float]], color: tuple[float, ...]) -> None:
    # A round shape, given by its edge.
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    batch = batch_for_shader(shader, "TRI_FAN", {"pos": edge})
    shader.uniform_float("color", color)
    batch.draw(shader)


def nearer(scale: float) -> Matrix:
    # Towards the eye, so nothing moves on the screen.
    projection = gpu.matrix.get_projection_matrix()
    step = 2 * _CLOSER * scale / (projection[0][0] * gpu.state.viewport_get()[2])
    if projection[3][3]:
        return Matrix.Translation((0, 0, step))
    return Matrix.Diagonal((1 - step, 1 - step, 1 - step, 1))


def guide(
    points: numpy.ndarray, color: tuple[float, float, float], strength: float, scale: float
) -> None:
    places = points.astype(numpy.float32)
    stroke(places, _EDGE * scale, (*_DARK, 0.45 * strength))
    stroke(places, _WIDTH * scale, (*color, strength))


def middle_of_the_view(context: bpy.types.Context) -> float:
    # The toolbar and the sidebar lie over the view when they are see-through.
    left, right = context.region.x, context.region.x + context.region.width
    for region in context.area.regions:
        if region.type == "UI":
            right = min(right, region.x)
        elif region.type == "TOOLS":
            left = max(left, region.x + region.width)
    return (left + right) / 2 - context.region.x


def write(text: str, middle: tuple[float, float], scale: float) -> None:
    font = 0
    blf.size(font, _TEXT_SIZE * scale)
    blf.color(font, 1, 1, 1, 0.8)
    width, _ = blf.dimensions(font, text)
    blf.position(font, middle[0] - width / 2, middle[1], 0)
    blf.draw(font, text)
