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
# Enough for every colour of the lines and the one under the mouse, in a few views.
_KEPT = 12


def circle(middle: Sequence[float], radius: float) -> list[tuple[float, float]]:
    turns = [math.tau * corner / _CORNERS for corner in range(_CORNERS + 1)]
    return [
        (middle[0] + radius * math.cos(turn), middle[1] + radius * math.sin(turn)) for turn in turns
    ]


def stroke(places: Sequence[Sequence[float]], width: float, color: tuple[float, ...]) -> None:
    _draw_line(batch_for_shader(_line_shader(), "LINE_STRIP", {"pos": places}), width, color)


def _line_shader() -> gpu.types.GPUShader:
    return gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")


def _draw_line(batch: gpu.types.GPUBatch, width: float, color: tuple[float, ...]) -> None:
    shader = _line_shader()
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


class Guides:
    # The lines that guide the quads. A model may have hundreds of them, so the graphics card keeps
    # the ones of each colour together from one frame to the next.
    def __init__(self) -> None:
        self._batches: dict[bytes, gpu.types.GPUBatch] = {}

    def draw(
        self,
        lines: Sequence[numpy.ndarray],
        color: tuple[float, float, float],
        strength: float,
        scale: float,
    ) -> None:
        places = pieces(lines)
        if not len(places):
            return
        batch = self._batch(places)
        _draw_line(batch, _EDGE * scale, (*_DARK, 0.45 * strength))
        _draw_line(batch, _WIDTH * scale, (*color, strength))

    def clear(self) -> None:
        self._batches.clear()

    def _batch(self, places: numpy.ndarray) -> gpu.types.GPUBatch:
        mark = places.tobytes()
        batch = self._batches.pop(mark, None)
        if batch is None:
            batch = batch_for_shader(_line_shader(), "LINES", {"pos": places})
        # The last one drawn goes last, so the first is the one nobody asks for any more.
        self._batches[mark] = batch
        while len(self._batches) > _KEPT:
            del self._batches[next(iter(self._batches))]
        return batch


def pieces(lines: Sequence[numpy.ndarray]) -> numpy.ndarray:
    # Both ends of every piece of every line.
    ends = [numpy.stack((line[:-1], line[1:]), axis=1).reshape(-1, 3) for line in lines]
    return numpy.concatenate([numpy.zeros((0, 3)), *ends]).astype(numpy.float32)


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
