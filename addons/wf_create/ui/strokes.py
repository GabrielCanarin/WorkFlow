# Lines, circles and discs that the brushes and the pen draw over the view.
import math
from collections.abc import Sequence

import gpu
from gpu_extras.batch import batch_for_shader

_CORNERS = 64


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
