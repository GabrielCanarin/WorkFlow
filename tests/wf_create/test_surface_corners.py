import numpy
import pytest
from surface_shapes import cube
from test_surface_fit import grid

from wf_create.services.polylines import Line
from wf_create.services.surface_corners import Corners, are_corners

pytestmark = pytest.mark.blender

QUAD = 1 / 6


def across(way: tuple[float, float], place: float = 0.0) -> Line:
    # A straight line over the grid.
    x, y = way
    steps = numpy.linspace(-1, 1, 20)[:, None]
    return Line(steps * numpy.array((x, y, 0.0)) + numpy.array((place, 0, 0)))


def test_only_a_line_where_the_surface_turns_is_a_corner():
    box = cube(20)
    edge = Line(numpy.array([(1.0, -0.8, 1), (1, 0.8, 1)]))
    flat = Line(numpy.array([(0.0, -0.8, 1), (0, 0.8, 1)]))

    assert are_corners([edge, flat], box, 0.1) == [True, False]


def test_riders_are_the_closest_row_along_a_crease():
    points, quads = grid(12)

    riders = Corners.of([across((0, 1), 0.06)], QUAD).riders(points, quads)

    assert set(riders.vertices) == set(numpy.flatnonzero(numpy.isclose(points[:, 0], 0)))
    held = riders.hold(points)
    assert held[riders.vertices, 0] == pytest.approx(0.06)
    others = numpy.setdiff1d(numpy.arange(len(points)), riders.vertices)
    assert (held[others] == points[others]).all()


def test_no_row_follows_a_crease_that_cuts_the_quads_slantwise():
    points, quads = grid(12)

    riders = Corners.of([across((1, 1))], QUAD).riders(points, quads)

    assert not len(riders.vertices)


def test_released_riders_stay_where_they_are():
    points, quads = grid(12)
    riders = Corners.of([across((0, 1), 0.06)], QUAD).riders(points, quads)

    riders.release(points[:, 1] > 0)

    assert (riders.hold(points)[points[:, 1] > 0] == points[points[:, 1] > 0]).all()
    assert len(riders.vertices) == 7


def test_without_creases_nothing_is_held():
    points, quads = grid(4)

    assert (Corners.of([], QUAD).riders(points, quads).hold(points) == points).all()
