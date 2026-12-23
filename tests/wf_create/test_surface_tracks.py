import numpy
import pytest

from wf_create.services.polylines import Line
from wf_create.services.surface_tracks import Riders, Tracks

pytestmark = pytest.mark.blender

QUAD = 1.0
# The quads are made on a flat line and laid on one that stands higher.
MADE = Line(numpy.array([(0.0, 0, 0), (5, 0, 0), (10, 0, 0)]))
LAID = Line(MADE.points + numpy.array((0, 0, 2)))
VERTICES = numpy.array([(2.0, 0, 0), (7, 0.01, 0), (4, 0.5, 0)])


def test_riders_start_on_the_line_the_quads_are_laid_on():
    riders = Tracks.of([MADE], [LAID]).riders(VERTICES, QUAD)

    placed = riders.start(VERTICES)

    assert placed[0] == pytest.approx((2, 0, 2), abs=0.03)
    assert placed[1] == pytest.approx((7, 0, 2), abs=0.03)
    # Half a quad away from the line it was not made on it.
    assert placed[2].tolist() == [4, 0.5, 0]


def test_riders_stay_on_their_own_line_beside_another():
    beside = Line(LAID.points + numpy.array((0, 0.04, 0)))
    apart = Line(MADE.points + numpy.array((0, 3, 0)))
    riders = Tracks.of([MADE, apart], [LAID, beside]).riders(VERTICES, QUAD)

    held = riders.hold(numpy.array([(3.0, 0.04, 2.3), (7, 0, 2), (4, 0.5, 0)]))

    assert held[0] == pytest.approx((3, 0, 2), abs=0.03)


def test_riders_let_go_of_the_vertices_asked_for():
    riders = Tracks.of([MADE], [LAID]).riders(VERTICES, QUAD)

    riders.release(numpy.array([True, False, False]))

    held = riders.hold(VERTICES)
    assert held[0].tolist() == VERTICES[0].tolist()
    assert held[1, 2] == pytest.approx(2)


def test_without_lines_nothing_rides():
    riders = Tracks.of([], []).riders(VERTICES, QUAD)

    assert riders.hold(VERTICES) is VERTICES
    assert numpy.array_equal(riders.start(VERTICES), VERTICES)
    assert Riders.none().hold(VERTICES) is VERTICES
