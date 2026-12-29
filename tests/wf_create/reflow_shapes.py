# Sheets with folds, a boss or a knot of ridges on them, for the lines that rows follow.
from collections.abc import Sequence

import numpy
from surface_shapes import flat

from wf_create.core.mirror import Plane
from wf_create.reflow.shape import Surface
from wf_create.services.polylines import Line

QUAD = 3.0
SIDE = 120


def raised(profile) -> tuple[numpy.ndarray, numpy.ndarray]:
    # A flat sheet of 40 by 40 quads, raised by the profile of the distance from its middle.
    points, triangles = flat(SIDE, SIDE)
    away = numpy.linalg.norm(points[:, :2] - SIDE / 2, axis=1)
    points[:, 2] = profile(away / QUAD)
    return points, triangles


def boss(away: numpy.ndarray) -> numpy.ndarray:
    # Two quads high, four quads to its side.
    return 2 * QUAD * numpy.exp(-((away / 4) ** 5))


def knob(away: numpy.ndarray) -> numpy.ndarray:
    # Narrow rings, one beside the other, within two and a half quads.
    return numpy.where(away < 2.5, 0.4 * QUAD * numpy.cos(away * 6), 0)


def folded(radius: float) -> tuple[numpy.ndarray, numpy.ndarray]:
    # A sheet that turns down in a quarter of a circle, half way along it.
    points, triangles = flat(SIDE, SIDE)
    along = points[:, 0] - SIDE / 2
    turn = numpy.clip(along / radius, 0, numpy.pi / 2)
    past = numpy.maximum(along - radius * numpy.pi / 2, 0)
    points[:, 0] = numpy.minimum(along, 0) + radius * numpy.sin(turn)
    points[:, 2] = radius * (numpy.cos(turn) - 1) - past
    return points, triangles


def roof(edge: float = 30.0) -> tuple[numpy.ndarray, numpy.ndarray]:
    # A sheet, level up to so far on either side of its middle, that falls away steeply from there.
    points, triangles = flat(SIDE, SIDE)
    points[:, 0] -= SIDE / 2
    points[:, 2] = -2 * numpy.maximum(numpy.abs(points[:, 0]) - edge, 0)
    return points, triangles


def straight(start: Sequence[float], end: Sequence[float], count: int = 60) -> Line:
    return Line(numpy.linspace(start, end, count))


def surface_of(
    mesh: tuple[numpy.ndarray, numpy.ndarray],
    corners: Sequence[Line] = (),
    mirror: Plane | None = None,
    unlike: numpy.ndarray | None = None,
) -> Surface:
    points, triangles = mesh
    if unlike is None:
        unlike = numpy.zeros(len(points), dtype=bool)
    return Surface(points, triangles, points, points, list(corners), mirror, unlike)
