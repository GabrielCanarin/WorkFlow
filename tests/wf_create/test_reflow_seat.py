import numpy
import pytest
from surface_shapes import cube

from wf_create.core.mirror import Plane
from wf_create.reflow.seat import Seat

POINTS = cube(2).points


def test_seat_of_a_shape_of_one_unit_in_the_middle_changes_nothing():
    points = POINTS / 2

    placed = Seat.of(points, ()).placed(points)

    assert (placed == points).all()


@pytest.mark.parametrize("size", [1e-6, 0.01, 300.0, 1e7])
@pytest.mark.parametrize("away", [0.0, 1.0, 1e4])
def test_seat_makes_every_shape_about_one_unit_large_near_the_middle(size, away):
    points = (POINTS + away) * size

    seat = Seat.of(points, ())
    placed = seat.placed(points)

    assert 0.7 <= numpy.ptp(placed, axis=0).max() <= 1.5
    assert numpy.abs(placed).max() < 8
    assert seat.back(placed) == pytest.approx(points, rel=1e-12)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_seat_turns_a_mirror_to_the_first_axis_and_its_middle(axis):
    plane = Plane(axis, 0.25, -1)

    seat = Seat.of(POINTS, (plane,))
    placed = seat.placed(POINTS)

    assert seat.plane(plane) == Plane(0, 0.0, -1)
    assert placed[:, 0] / seat.scale == pytest.approx(POINTS[:, axis] - 0.25)
    assert seat.back(placed) == pytest.approx(POINTS)


def test_seat_turns_two_mirrors_together():
    planes = Plane(1, 0.25, -1), Plane(2, 0.5)

    seat = Seat.of(POINTS, planes)

    assert [seat.plane(plane) for plane in planes] == [Plane(0, 0.0, -1), Plane(1, 0.0)]


def test_seat_never_turns_a_shape_inside_out():
    seat = Seat.of(POINTS, (Plane(1, 0.0),))

    assert numpy.linalg.det(seat.placed(numpy.eye(3))) > 0


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_seat_turns_the_way_a_point_faces_with_the_point(axis):
    seat = Seat.of(POINTS * 40 + 3, (Plane(axis, 3.0, 1),))
    ways = numpy.eye(3)

    turned = seat.turned(ways)

    start = seat.placed(POINTS[:3])
    assert seat.placed(POINTS[:3] + ways) - start == pytest.approx(turned * seat.scale)
