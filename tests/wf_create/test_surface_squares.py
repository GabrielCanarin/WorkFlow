import numpy
import pytest

from wf_create.services.surface_squares import squared_up

pytestmark = pytest.mark.blender


def sheet(side: int) -> tuple[numpy.ndarray, numpy.ndarray]:
    x, y = numpy.meshgrid(numpy.arange(side + 1.0), numpy.arange(side + 1.0), indexing="ij")
    points = numpy.stack((x, y, numpy.zeros_like(x)), axis=2).reshape(-1, 3)
    corner = (numpy.arange(side)[:, None] * (side + 1) + numpy.arange(side)).reshape(-1)
    return points, numpy.stack((corner, corner + side + 1, corner + side + 2, corner + 1), axis=1)


def worst_corner(points: numpy.ndarray, quads: numpy.ndarray) -> float:
    corners = points[quads]
    after = numpy.roll(corners, -1, axis=1) - corners
    before = numpy.roll(corners, 1, axis=1) - corners
    lengths = numpy.linalg.norm(after, axis=2) * numpy.linalg.norm(before, axis=2)
    return float(numpy.abs((after * before).sum(axis=2) / lengths).max())


def test_squared_up_straightens_the_corners_of_skewed_quads():
    points, quads = sheet(8)
    inside = ((points[:, :2] > 0) & (points[:, :2] < 8)).all(axis=1)
    points[inside, :2] += numpy.random.default_rng(0).uniform(-0.3, 0.3, (inside.sum(), 2))

    squared = squared_up(points, quads, lambda moved: moved)

    assert worst_corner(squared, quads) < 0.5 * worst_corner(points, quads)


def test_squared_up_keeps_a_grid_of_rectangles_of_different_sizes():
    points, quads = sheet(8)
    points[:, 0] **= 1.3

    assert squared_up(points, quads, lambda moved: moved) == pytest.approx(points)


def test_squared_up_moves_the_vertices_of_an_edge_only_along_it():
    points, quads = sheet(8)
    folded = numpy.maximum(points[:, 0] - 4, 0)
    points[:, 0] -= folded
    points[:, 2] = -folded
    edge = numpy.flatnonzero((points[:, 0] == 4) & (points[:, 2] == 0))
    points[edge[4], 1] += 0.4

    squared = squared_up(points, quads, lambda moved: moved)

    assert squared[edge][:, [0, 2]] == pytest.approx(points[edge][:, [0, 2]])
    assert abs(squared[edge[4], 1] - 4) < 0.2


def test_squared_up_keeps_the_corners_of_an_open_sheet():
    points, quads = sheet(4)
    points[:, 0] += 0.5 * points[:, 1]

    squared = squared_up(points, quads, lambda moved: moved)

    assert squared[[0, 4, 20, 24]] == pytest.approx(points[[0, 4, 20, 24]])
