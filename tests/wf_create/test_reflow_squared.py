import numpy
import pytest
from reflow_rings import MIDDLE, sheet
from reflow_shapes import QUAD

from wf_create.reflow.quad_mesh import QuadMesh
from wf_create.reflow.rings.forms import Forms
from wf_create.reflow.rings.ground import Ground
from wf_create.reflow.rings.squared import (
    boxes_of,
    firm_vertices,
    rows_from,
    squared,
    squares_of,
)

pytestmark = pytest.mark.blender


def shaken() -> tuple[QuadMesh, Ground]:
    # A sheet whose vertices were moved about by up to a quarter of a quad.
    shape, mesh = sheet(numpy.zeros_like)
    away = numpy.random.default_rng(5).uniform(-QUAD / 4, QUAD / 4, (len(mesh.points), 2))
    inside = numpy.abs(mesh.points[:, :2] - MIDDLE).max(axis=1) < MIDDLE - QUAD
    points = mesh.points.copy()
    points[inside, :2] += away[inside]
    return QuadMesh(points, mesh.quads), Ground(shape, Forms(shape.quad, None, []))


def _share(mesh: QuadMesh) -> float:
    # How many times as long as its second side the first one of a quad is, on the mean.
    corners = mesh.points[mesh.quads]
    first, second = (
        numpy.linalg.norm(corners[:, at] - corners[:, at - 1], axis=1).mean() for at in (1, 2)
    )
    return float(first / second)


def test_a_square_is_its_own_closest_square():
    square = numpy.array([[[0.0, 0, 1], [2, 0, 1], [2, 2, 1], [0, 2, 1]]])

    squares = squares_of(square)

    assert squares.corners == pytest.approx(square)
    assert squares.size == pytest.approx([2**0.5])
    assert squares.off == pytest.approx([0])


def test_a_long_quad_is_farther_from_a_square_than_a_short_one():
    short, long = (
        numpy.array([[0.0, 0, 0], [length, 0, 0], [length, 1, 0], [0, 1, 0]]) for length in (1.2, 3)
    )

    off = squares_of(numpy.stack((short, long))).off

    assert 0 < off[0] < off[1]


def test_a_long_quad_is_its_own_closest_box():
    long = numpy.array([[[0.0, 1, 0], [0, 4, 0], [0, 4, 1], [0, 1, 1]]])

    boxes = boxes_of(long, numpy.array([3.0]))

    assert boxes.corners == pytest.approx(long)
    assert boxes.size == pytest.approx([10**0.5 / 2])
    assert boxes.off == pytest.approx([0])


def test_boxes_as_long_as_wide_are_squares():
    quad = numpy.array([[[0.0, 0, 0], [2, 0.3, 0.1], [1.8, 1.5, 0], [-0.2, 1, 0]]])

    boxes, squares = boxes_of(quad, numpy.ones(1)), squares_of(quad)

    assert boxes.corners == pytest.approx(squares.corners)
    assert boxes.size == pytest.approx(squares.size)
    assert boxes.off == pytest.approx(squares.off)


def test_squared_makes_the_quads_squarer():
    mesh, ground = shaken()
    free = numpy.ones(len(mesh.points))
    free[firm_vertices(mesh, ground)] = 0

    points = squared(mesh, free, ground, 60)

    before, after = (squares_of(each[mesh.quads]).off.mean() for each in (mesh.points, points))
    assert after < before / 10


def test_squared_keeps_thin_rows_when_they_should_be_thin():
    mesh, ground = shaken()
    thin = QuadMesh(mesh.points * (1, 0.3, 1), mesh.quads)
    free = numpy.ones(len(mesh.points))
    free[firm_vertices(thin, ground)] = 0
    longer = numpy.full(len(mesh.quads), _share(thin))

    points = squared(thin, free, ground, 60, longer=longer)

    before, after = (
        boxes_of(each[mesh.quads], longer).off.mean() for each in (thin.points, points)
    )
    assert after < before / 10


def test_squared_leaves_what_is_not_free():
    mesh, ground = shaken()
    free = numpy.zeros(len(mesh.points))

    assert squared(mesh, free, ground, 3) == pytest.approx(mesh.points)

    free[:: len(free) // 7] = 1
    points = squared(mesh, free, ground, 3)
    assert points[free == 0] == pytest.approx(mesh.points[free == 0])


def test_rows_are_counted_from_the_nearest_vertex():
    _, mesh = sheet(numpy.zeros_like)
    corner = numpy.array([0])

    rows = rows_from(mesh, corner, 5)

    steps = (mesh.points[:, :2] / QUAD).round().sum(axis=1)
    assert rows == pytest.approx(numpy.minimum(steps, 5))
