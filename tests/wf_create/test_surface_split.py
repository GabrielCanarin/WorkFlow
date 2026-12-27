import numpy
import pytest
from surface_shapes import cube, cylinder

from wf_create.services.polylines import Line
from wf_create.services.surface_split import divisions

pytestmark = pytest.mark.blender

QUAD = 0.1


def ring_at(height: float, *, share: float = 1.0) -> Line:
    turn = numpy.linspace(0, share * 2 * numpy.pi, 120)
    places = numpy.stack((numpy.cos(turn), numpy.sin(turn), 0 * turn + height), axis=1)
    return Line(places, closed=share == 1)


def test_divisions_go_around_a_tube_where_a_corner_does():
    (line,) = divisions(cylinder(), [ring_at(2.02)], QUAD)

    assert line.closed
    assert line.length == pytest.approx(2 * numpy.pi, rel=0.05)
    assert line.points[:, 2] == pytest.approx(2.02, abs=0.02)


def test_divisions_close_the_gap_of_a_corner_that_stops_short():
    (line,) = divisions(cylinder(), [ring_at(2.02, share=0.97)], QUAD)

    assert line.closed
    assert line.length == pytest.approx(2 * numpy.pi, rel=0.05)


def test_divisions_need_corners_all_around_a_part():
    assert not divisions(cylinder(), [ring_at(2.02, share=0.5)], QUAD)
    assert not divisions(cube(), [], QUAD)


def test_divisions_so_close_that_no_row_fits_between_are_one():
    lines = divisions(cylinder(120, 80), [ring_at(2.0), ring_at(2.15)], QUAD)

    assert len(lines) == 1


def test_divisions_leave_a_small_part_with_the_one_around_it():
    # A square of three quads on the side of a box.
    x = numpy.array([-1, 1, 1, -1, -1]) * 1.5 * QUAD
    y = numpy.array([-1, -1, 1, 1, -1]) * 1.5 * QUAD
    square = Line(numpy.stack((x, y, 0 * x + 1), axis=1), closed=True)

    assert not divisions(cube(60), [square], QUAD)
