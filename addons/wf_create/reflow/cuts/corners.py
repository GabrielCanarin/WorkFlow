# The corners where cuts meet: every part there gets a vertex exactly on them, with an even number
# of quads from each one to the next, so that both sides of a cut can have as many.
from collections.abc import Sequence
from dataclasses import replace

import numpy

from ...services.polylines import Line, above_mirror, point_tree, reflected
from ...services.surface_gaps import border_loops
from ..quad_mesh import QuadMesh
from .borders import ONE_PLACE, Part

# In vertices: how far along the border from the nearest one a corner may go.
_NEAR = 3


def with_corners(part: Part, lines: Sequence[Line]) -> Part:
    corners = _corners(part, lines)
    if not len(corners):
        return part
    points, mesh = part.mesh.points.copy(), part.mesh
    loops = border_loops(mesh.quads)
    away = [point_tree(mesh.points[loop]).nearest(corners)[1] for loop in loops]
    loop_of = numpy.argmin(away, axis=0)
    places = point_tree(mesh.points)
    for number in numpy.unique(loop_of).tolist():
        own = corners[loop_of == number]
        chosen = _vertices_for(mesh.points[loops[number]], own)
        if chosen is None:
            continue
        at, goals = _moved(mesh.points[loops[number]], own, chosen)
        vertices = numpy.array(loops[number])[at]
        if part.mirror is not None:
            twins = places.nearest(reflected(mesh.points[vertices], part.mirror))[0]
            points[twins] = reflected(goals, part.mirror)
        points[vertices] = goals
    return replace(part, mesh=QuadMesh(points, mesh.quads))


def _corners(part: Part, lines: Sequence[Line]) -> numpy.ndarray:
    # One of each, and of those alike across the mirror the one on the side that is made.
    ends = [line.points[[0, -1]] for line in lines if not line.closed]
    found = numpy.concatenate(ends) if ends else numpy.zeros((0, 3))
    if part.mirror is not None:
        found = found[above_mirror(found, part.mirror) > 0]
    kept: list[numpy.ndarray] = []
    for place in found:
        if all(numpy.linalg.norm(place - other) > ONE_PLACE * part.quad for other in kept):
            kept.append(place)
    return numpy.array(kept).reshape(-1, 3)


def _vertices_for(loop: numpy.ndarray, corners: numpy.ndarray) -> numpy.ndarray | None:
    # Every second vertex of a border may be a corner. None where they do not all find one.
    away = numpy.linalg.norm(loop[:, None] - corners, axis=2)
    nearest, steps = away.argmin(axis=0), numpy.arange(-_NEAR, _NEAR + 1)
    best, found = numpy.inf, None
    for first in (0, 1) if len(corners) > 1 else (None,):
        chosen: list[int] = []
        for corner in numpy.argsort(nearest, kind="stable").tolist():
            tries = (nearest[corner] + steps) % len(loop)
            tries = [
                at
                for at in tries.tolist()
                if at not in chosen and (first is None or at % 2 == first)
            ]
            if not tries:
                return None
            chosen.append(min(tries, key=away[:, corner].__getitem__))
        order = numpy.argsort(nearest, kind="stable")
        price = float(away[chosen, order].sum())
        if price < best and _in_order(chosen):
            best, found = price, numpy.array(chosen)[numpy.argsort(order)]
    return found


def _moved(
    loop: numpy.ndarray, corners: numpy.ndarray, chosen: numpy.ndarray
) -> tuple[list[int], numpy.ndarray]:
    # Which vertices of the border go where. One that was closer to a corner than the chosen one is
    # left behind it, halfway to the next, and not in the same place.
    goals: dict[int, numpy.ndarray] = {}
    nearest = numpy.linalg.norm(loop[:, None] - corners, axis=2).argmin(axis=0)
    for corner, near, at in zip(corners, nearest.tolist(), chosen.tolist(), strict=True):
        steps = (at - near + len(loop) // 2) % len(loop) - len(loop) // 2
        way = int(numpy.sign(steps))
        beyond = loop[(near - way) % len(loop)]
        for step in range(1, abs(steps) + 1):
            share = step / (abs(steps) + 1)
            goals[(at - step * way) % len(loop)] = corner + share * (beyond - corner)
    goals |= dict(zip(chosen.tolist(), corners, strict=True))
    return list(goals), numpy.array(list(goals.values()))


def _in_order(chosen: Sequence[int]) -> bool:
    # They went round the loop once.
    return bool((numpy.diff([*chosen, chosen[0]]) < 0).sum() <= 1)
