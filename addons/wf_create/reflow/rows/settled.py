# After the finish the sheets that were laid again go back to their thin rows at the hem, little by
# little from the row they hang from.
from collections.abc import Sequence

import numpy

from ...services.polylines import point_tree
from ..native import folded_points
from ..quad_mesh import QuadMesh
from ..shape import Shape
from .guide_places import spaced
from .relaid import LaidSheet
from .walls import Walls

# After so many rows a vertex goes all of its way, which is this part of the way to its line.
_SOFT_ROWS, _FULL = 5, 0.8
# In quads: the step between the places of a guide, how near one the edge row goes onto it, and how
# far it stays from the row on the other wall.
_GUIDE_STEP, _ON_GUIDE, _APART = 0.1, 0.35, 0.15
# In quads: how near the shape a vertex goes back onto it.
_ON_SHAPE = 0.12
_FOLD_ROUNDS, _HALF_ROUNDS = 20, 8


def settled(shape: Shape, mesh: QuadMesh, sheets: Sequence[LaidSheet], quad: float) -> QuadMesh:
    points = mesh.points
    for sheet in sheets:
        points = _settled(shape, QuadMesh(points, mesh.quads), sheet, quad)
    return QuadMesh(points, mesh.quads)


def _settled(shape: Shape, mesh: QuadMesh, sheet: LaidSheet, quad: float) -> numpy.ndarray:
    before, quads = mesh.points, mesh.quads
    # Below the row that the sheet hangs from: that one stays.
    walls = [wall[1:] for wall in (sheet.front, sheet.back)]
    goals = [_goals(mesh, sheet, wall, side) for wall, side in ((sheet.front, 1), (sheet.back, -1))]
    if shape.guides:
        _onto_guide(shape, goals, quad)
    points = before.copy()
    for wall, goal in zip(walls, goals, strict=True):
        shares = numpy.minimum(1, numpy.arange(1, len(wall) + 1) / _SOFT_ROWS)
        shares = _FULL * shares * shares * (3 - 2 * shares)
        for names, places, share in zip(wall, goal, shares.tolist(), strict=True):
            for vertex, place in zip(names.tolist(), places, strict=True):
                moved = (1 - share) * before[vertex] + share * place
                on_shape = sheet.edge.walls.nearest(moved)
                near = numpy.linalg.norm(on_shape - moved) < _ON_SHAPE * quad
                points[vertex] = on_shape if near else moved
    folded = folded_points(mesh)
    for turn in range(_FOLD_ROUNDS):
        fold = folded_points(QuadMesh(points, quads)) & ~folded
        if not fold.any():
            break
        half = 0.5 * points[fold] + 0.5 * before[fold]
        points[fold] = half if turn < _HALF_ROUNDS else before[fold]
    return Walls(quads).kept(before, points)


def _goals(mesh: QuadMesh, sheet: LaidSheet, wall: numpy.ndarray, side: int) -> numpy.ndarray:
    # Where each vertex would lie on its line, by row and by column.
    plane = sheet.edge.walls.plane
    flat = sheet.grid.under(plane.flat(mesh.points[wall[0]]))[1:]
    places = [sheet.edge.lifted(place, side) for place in flat.reshape(-1, 2)]
    return numpy.array(places).reshape(*flat.shape[:2], 3)


def _onto_guide(shape: Shape, goals: list[numpy.ndarray], quad: float) -> None:
    # One of the two edge rows goes onto the guide there, when there is one: the nearer one.
    places = [spaced(line, _GUIDE_STEP * quad).points for line in shape.guides]
    guides = point_tree(numpy.concatenate(places))
    border = _border(*goals[0].shape[:2])
    found = [[guides.find(goal[at]) for at in border] for goal in goals]
    away = [numpy.mean([min(one[2] / quad, 1) for one in own]) for own in found]
    nearer = int(numpy.argmin(away))
    goal, other = goals[nearer], goals[1 - nearer]
    for at, (place, _, distance) in zip(border, found[nearer], strict=True):
        apart = numpy.linalg.norm(numpy.array(place) - other[at])
        if distance < _ON_GUIDE * quad and apart > _APART * quad:
            goal[at] = place


def _border(rows: int, columns: int) -> list[tuple[int, int]]:
    # Down one side where the vertices go all of their way, along the hem and up the other side.
    down = range(_SOFT_ROWS - 1, rows)
    left = [(row, 0) for row in down]
    hem = [(rows - 1, column) for column in range(1, columns)]
    return left + hem + [(row, columns - 1) for row in down[:-1]]
