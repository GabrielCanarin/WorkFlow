# Round tubes of quads, closed by domes or open, with irregular vertices where a test wants them.
# A quad is one unit long.
import math

import numpy

from wf_create.reflow.quad_mesh import QuadMesh
from wf_create.reflow.shape import Shape
from wf_create.services.polylines import Line
from wf_create.services.surface_topology import halves

COLUMNS, ROWS = 16, 24
RADIUS = COLUMNS / math.tau


def turned(profile: list[tuple[float, float]], columns: int = COLUMNS) -> QuadMesh:
    # Rows round z, each with its radius and height, from low to high, with a dome at both ends:
    # only the eight corners of the domes are irregular.
    side, rows = columns // 4, len(profile) - 1
    quads = []
    for i in range(side):
        for j in range(side):
            square = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            quads.append([(*corner, rows) for corner in square])
            quads.append([(*corner, 0) for corner in reversed(square)])
    round_ = _round_the_square(side)
    for row in range(rows):
        for first, after in zip(round_, round_[1:] + round_[:1], strict=True):
            quads.append([(*first, row), (*after, row), (*after, row + 1), (*first, row + 1)])
    lattice, quads = numpy.unique(numpy.array(quads).reshape(-1, 3), axis=0, return_inverse=True)
    points = [_on_a_row((2 * x / side - 1, 2 * y / side - 1), profile, z) for x, y, z in lattice]
    return QuadMesh(numpy.array(points), quads.reshape(-1, 4))


def capsule(finer: int = 1) -> QuadMesh:
    profile = [(RADIUS, row / finer) for row in range(ROWS * finer + 1)]
    return turned(profile, COLUMNS * finer)


def bottle(finer: int = 1) -> QuadMesh:
    # A thick body with a neck three times as thin on it, from height 0 up.
    corners = [(3 * RADIUS, -12), (3 * RADIUS, -1), (RADIUS, 0), (RADIUS, ROWS)]
    steps = numpy.r_[
        numpy.linspace(0, 1, 6), numpy.linspace(1, 2, 6), numpy.linspace(2, 3, ROWS + 1)
    ]
    steps = numpy.unique(steps)
    steps = numpy.interp(
        numpy.linspace(0, len(steps) - 1, (len(steps) - 1) * finer + 1), range(len(steps)), steps
    )
    radius, height = (
        numpy.interp(steps, range(4), values) for values in zip(*corners, strict=True)
    )
    return turned(list(zip(radius, height, strict=True)), COLUMNS * finer)


def _round_the_square(side: int) -> list[tuple[int, int]]:
    way = range(side)
    return (
        [(i, 0) for i in way]
        + [(side, i) for i in way]
        + [(side - i, side) for i in way]
        + [(0, side - i) for i in way]
    )


def _on_a_row(
    place: tuple[float, float], profile: list[tuple[float, float]], row: int
) -> tuple[float, float, float]:
    # place: on the square from -1 to 1 that a dome is made of.
    out = max(map(abs, place))
    radius, height = profile[row]
    if row in {0, len(profile) - 1}:
        height += math.cos(out * math.pi / 2) * radius * (1 if row else -1)
        radius *= math.sin(out * math.pi / 2)
    angle = _even_angle(place[0] / out, place[1] / out) if out else 0
    return radius * math.cos(angle), radius * math.sin(angle), height


def _even_angle(x: float, y: float) -> float:
    # Evenly spaced round the square is evenly spaced round the tube.
    if abs(y) >= abs(x):
        return math.copysign(math.pi / 2, y) - math.copysign(math.pi / 4, y) * x
    return y * math.pi / 4 if x > 0 else math.pi - y * math.pi / 4


def open_tube(columns: int = COLUMNS, rows: int = ROWS) -> QuadMesh:
    turn = numpy.tile(numpy.arange(columns), rows + 1)
    row = numpy.repeat(numpy.arange(rows + 1), columns)
    angle = turn * math.tau / columns
    points = numpy.stack((RADIUS * numpy.cos(angle), RADIUS * numpy.sin(angle), row), axis=1)
    first = numpy.arange(columns * rows)
    beside = first - first % columns + (first + 1) % columns
    return QuadMesh(points, numpy.stack((first, beside, beside + columns, first + columns), 1))


def quad_at(mesh: QuadMesh, angle: float, height: float) -> int:
    # The quad nearest to an angle round the tube, in degrees, and a height.
    turn = math.radians(angle)
    place = (RADIUS * math.cos(turn), RADIUS * math.sin(turn), height)
    middles = mesh.points[mesh.quads].mean(axis=1)
    return int(numpy.linalg.norm(middles - place, axis=1).argmin())


def with_a_hole(mesh: QuadMesh, angle: float, height: float) -> QuadMesh:
    return QuadMesh(mesh.points, numpy.delete(mesh.quads, quad_at(mesh, angle, height), axis=0))


def dented(mesh: QuadMesh, places: list[tuple[float, float]]) -> QuadMesh:
    # The quads at these places, an angle and a height, closed along a diagonal: each leaves three
    # irregular vertices.
    points, same = mesh.points.copy(), numpy.arange(len(mesh.points))
    closed = [quad_at(mesh, *place) for place in places]
    for kept, _, gone, _ in mesh.quads[closed].tolist():
        points[kept] = (points[kept] + points[gone]) / 2
        same[gone] = kept
    used, quads = numpy.unique(same[numpy.delete(mesh.quads, closed, axis=0)], return_inverse=True)
    return QuadMesh(points[used], quads.reshape(-1, 4))


def together(*meshes: QuadMesh) -> QuadMesh:
    first = numpy.cumsum([0, *(len(mesh.points) for mesh in meshes[:-1])])
    quads = [mesh.quads + start for mesh, start in zip(meshes, first, strict=True)]
    return QuadMesh(numpy.concatenate([mesh.points for mesh in meshes]), numpy.concatenate(quads))


def moved(mesh: QuadMesh, way: tuple[float, float, float]) -> QuadMesh:
    return QuadMesh(mesh.points + way, mesh.quads)


def mirrored(mesh: QuadMesh) -> QuadMesh:
    # The first corner stays the first, so that both sides split into the same triangles.
    return QuadMesh(mesh.points * [-1, 1, 1], mesh.quads[:, [0, 3, 2, 1]])


def shape_of(
    surface: QuadMesh,
    guides: tuple[Line, ...] = (),
    mirror: float | None = None,
    quad: float = 1.0,
) -> Shape:
    return Shape(
        points=surface.points,
        triangles=halves(surface.quads),
        quad=quad,
        guides=list(guides),
        mirror=mirror,
        unlike=None,
    )


def ring_at(height: float, radius: float = RADIUS) -> Line:
    angle = numpy.linspace(0, math.tau, 65)
    circle = (radius * numpy.cos(angle), radius * numpy.sin(angle), numpy.full(65, height))
    points = numpy.stack(circle, axis=1)
    points[-1] = points[0]
    return Line(points, True)


def irregular(mesh: QuadMesh) -> numpy.ndarray:
    valence = numpy.bincount(mesh.quads.ravel(), minlength=len(mesh.points))
    return numpy.flatnonzero(valence != 4)


def cube(side: int = 8) -> QuadMesh:
    quads = []
    for i in range(side):
        for j in range(side):
            square = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            for axis in range(3):
                for level, corners in ((side, square), (0, square[::-1])):
                    face = [(*corner, level) for corner in corners]
                    quads.append([tuple(numpy.roll(corner, axis + 1).tolist()) for corner in face])
    points, quads = numpy.unique(numpy.array(quads).reshape(-1, 3), axis=0, return_inverse=True)
    return QuadMesh(points.astype(float), quads.reshape(-1, 4))
