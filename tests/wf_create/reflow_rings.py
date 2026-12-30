# A sheet of straight rows of quads with something round in its middle, and the forms that rings are
# laid round. A quad is three units long.
import math

import numpy
from reflow_shapes import QUAD, SIDE, raised

from wf_create.reflow.guides.form import Form, Kind, frame
from wf_create.reflow.quad_mesh import QuadMesh, edge_uses
from wf_create.reflow.rings.forms import Forms
from wf_create.reflow.shape import Shape

MIDDLE = SIDE / 2


def sheet(profile, aside: float = 0.0) -> tuple[Shape, QuadMesh]:
    # aside: how much farther along x it lies.
    points, triangles = raised(profile)
    away = numpy.array([aside, 0, 0])
    mesh = rows(SIDE // int(QUAD), profile)
    shape = Shape(points + away, triangles, QUAD, [], None, None)
    return shape, QuadMesh(mesh.points + away, mesh.quads)


def rows(count: int, profile=numpy.zeros_like) -> QuadMesh:
    # So many quads to each side.
    x, y = numpy.meshgrid(*[numpy.arange(count + 1) * QUAD] * 2, indexing="ij")
    away = numpy.hypot(x - count * QUAD / 2, y - count * QUAD / 2) / QUAD
    points = numpy.stack((x, y, profile(away)), axis=2).reshape(-1, 3)
    first = (numpy.arange(count)[:, None] * (count + 1) + numpy.arange(count)).ravel()
    quads = numpy.stack((first, first + count + 1, first + count + 2, first + 1), axis=1)
    return QuadMesh(points, quads)


def both_sides(shape: Shape, mesh: QuadMesh) -> tuple[Shape, QuadMesh]:
    # With all of it once more on the other side of x = 0. The first corner stays the first.
    points = numpy.concatenate((shape.points, shape.points * [-1, 1, 1]))
    triangles = shape.triangles[:, [0, 2, 1]] + len(shape.points)
    triangles = numpy.concatenate((shape.triangles, triangles))
    quads = numpy.concatenate((mesh.quads, mesh.quads[:, [0, 3, 2, 1]] + len(mesh.points)))
    twice = numpy.concatenate((mesh.points, mesh.points * [-1, 1, 1]))
    return Shape(points, triangles, QUAD, [], 0.0, None), QuadMesh(twice, quads)


def form_on(
    shape: Shape,
    kind: Kind,
    radius: float,
    at: tuple[float, float] = (MIDDLE, MIDDLE),
    in_middle: bool = False,
) -> Form:
    # A round form on the upper side of a sheet. radius: in quads.
    middle, facing = shape.nearest(numpy.array([[*at, 0.0]]))[0][0], numpy.array([0, 0, 1.0])
    turn = numpy.arange(48) * math.tau / 48
    first, second = frame(facing)
    round_ = numpy.cos(turn)[:, None] * first + numpy.sin(turn)[:, None] * second
    line = shape.nearest(middle + radius * QUAD * round_)[0]
    return Form(kind, middle, facing, line, numpy.ones(48), radius * math.tau, 10.0, in_middle)


def forms_of(shape: Shape, *found: Form) -> Forms:
    return Forms(shape.quad, shape.mirror, list(found))


def valence(mesh: QuadMesh) -> numpy.ndarray:
    return numpy.bincount(mesh.quads.ravel(), minlength=len(mesh.points))


def closed_rows_round(mesh: QuadMesh, middle: numpy.ndarray) -> int:
    # How many closed walks of edges go straight on through regular points round a place.
    ahead = _straight_on(mesh)
    waiting, found = set(ahead), 0
    while waiting:
        walk = [waiting.pop()]
        while (step := ahead.get(walk[-1])) is not None and step in waiting:
            waiting.discard(step)
            walk.append(step)
        if step == walk[0]:
            found += _goes_round(mesh.points[[start for start, _ in walk]], middle)
    return found // 2


def _straight_on(mesh: QuadMesh) -> dict[tuple[int, int], tuple[int, int]]:
    # For each edge, as it is walked, the one that goes on straight from its end.
    count, ahead, turns = valence(mesh), {}, {}
    for quad in mesh.quads.tolist():
        for corner in range(4):
            before, point, after = quad[corner - 1], quad[corner], quad[(corner + 1) % 4]
            turns[before, point] = after
    for (before, point), beside in turns.items():
        if count[point] == 4 and (beside, point) in turns:
            ahead[before, point] = (point, turns[beside, point])
    return ahead


def _goes_round(walk: numpy.ndarray, middle: numpy.ndarray) -> bool:
    off = walk[:, :2] - middle[:2]
    angle = numpy.arctan2(off[:, 1], off[:, 0])
    turn = numpy.angle(numpy.exp(1j * (numpy.roll(angle, -1) - angle)))
    return abs(turn.sum()) > math.pi


def open_edges(mesh: QuadMesh) -> numpy.ndarray:
    edges, uses = edge_uses(mesh.quads)
    return edges[uses == 1]
