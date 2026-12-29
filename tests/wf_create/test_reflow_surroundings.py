import numpy
import pytest
from quad_doubles import needs_engine
from reflow_rings import QUAD, rows, sheet

from wf_create.reflow.quad_mesh import QuadMesh
from wf_create.reflow.rings.squares import ways_of
from wf_create.reflow.rings.surroundings import (
    Movable,
    RingLine,
    Surroundings,
    Wanted,
    straight_rows,
)

ALONG = numpy.array([1.0, 0, 0])


def test_straight_rows_run_both_ways_through_a_regular_point():
    found = straight_rows(rows(2).quads)

    assert {frozenset((first, last)) for first, _, last in found.tolist()} == {
        frozenset((1, 7)),
        frozenset((3, 5)),
    }
    assert found[:, 1].tolist() == [4, 4]


def test_straight_rows_leave_out_points_with_more_or_fewer_quads():
    cube_corner = numpy.array([(0, 1, 2, 3), (0, 3, 4, 5), (0, 5, 6, 1)])

    assert straight_rows(cube_corner).shape == (0, 3)


def test_straight_rows_leave_out_two_fans_that_touch():
    # Four quads round a point that do not close round it.
    fans = numpy.array([(0, 1, 2, 3), (0, 3, 4, 1), (0, 5, 6, 7), (0, 7, 8, 5)])

    assert straight_rows(fans).shape == (0, 3)


def evening_of(mesh: QuadMesh, ring: RingLine, middle=None, mirror=None):
    free = numpy.bincount(mesh.quads.ravel()) == 4
    stay = numpy.full(len(mesh.points), 0.01)
    return Surroundings(Movable(mesh.points, mesh.quads, free, stay, middle, mirror)).evening(ring)


def wanted(mesh: QuadMesh, way: numpy.ndarray = ALONG, kept: float = 0.1) -> Wanted:
    count = len(mesh.quads)
    return Wanted(QUAD, numpy.tile(way, (count, 1)), numpy.full(count, kept))


def round_line(middle: numpy.ndarray, radius: float) -> numpy.ndarray:
    turn = numpy.linspace(0, 2 * numpy.pi, 64, endpoint=False)
    return middle + radius * numpy.stack((numpy.cos(turn), numpy.sin(turn), 0 * turn), axis=1)


def square_row(mesh: QuadMesh, out: int) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The closed row so many quads out from the middle, and that middle.
    middle = mesh.points.mean(axis=0)
    away = numpy.abs(mesh.points - middle).max(axis=1)
    return numpy.flatnonzero(away == out * QUAD), middle


@pytest.mark.blender
@needs_engine
def test_evened_leaves_square_quads_where_they_are():
    shape, mesh = sheet(numpy.zeros_like)
    row, middle = square_row(mesh, 3)
    line = round_line(middle, 3 * QUAD)
    ring = RingLine(row, numpy.zeros(len(row)), line, ways_of(line))

    points = evening_of(mesh, ring).evened(mesh.points, shape.nearest, 10, wanted(mesh))

    assert points == pytest.approx(mesh.points, abs=0.01 * QUAD)


@pytest.mark.blender
@needs_engine
def test_evened_draws_the_ring_to_its_line():
    shape, mesh = sheet(numpy.zeros_like)
    row, middle = square_row(mesh, 3)
    line = round_line(middle, 3 * QUAD)
    ring = RingLine(row, numpy.full(len(row), 5.0), line, ways_of(line))

    points = evening_of(mesh, ring).evened(mesh.points, shape.nearest, 30, wanted(mesh))

    before, after = (
        numpy.abs(numpy.linalg.norm(places[row] - middle, axis=1) - 3 * QUAD)
        for places in (mesh.points, points)
    )
    assert after.max() < before.max() / 2
    assert numpy.median(after) < 0.1 * QUAD
    border = numpy.bincount(mesh.quads.ravel()) < 4
    assert (points[border] == mesh.points[border]).all()


@pytest.mark.blender
@needs_engine
def test_evened_keeps_the_middle_on_its_plane():
    shape, mesh = sheet(numpy.zeros_like)
    row, middle = square_row(mesh, 3)
    line = round_line(middle + QUAD * ALONG, 3 * QUAD)
    ring = RingLine(row, numpy.full(len(row), 5.0), line, ways_of(line))
    in_middle = mesh.points[:, 0] == middle[0]

    evening = evening_of(mesh, ring, in_middle, float(middle[0]))
    points = evening.evened(mesh.points, shape.nearest, 10, wanted(mesh))

    assert (points[in_middle, 0] == middle[0]).all()
    assert not (points[row] == mesh.points[row]).all()
