import numpy
import pytest
from surface_shapes import cube, flat

from wf_create.services.polylines import Line
from wf_create.services.surface_corners import nearness, strong_corners
from wf_create.services.surface_topology import Surface

pytestmark = pytest.mark.blender

QUAD = 3.0


def marked_sheet(profile, quads_long: int) -> Surface:
    # A sheet raised by the profile across it, along a stretch of its middle.
    points, triangles = flat(80, 80)
    along = numpy.abs(points[:, 1] - 40) <= quads_long * QUAD / 2
    points[:, 2] = numpy.where(along, profile(points[:, 0]), 0)
    return Surface.of(points, triangles)


def groove(x: numpy.ndarray) -> numpy.ndarray:
    return numpy.where(numpy.abs(x - 40) < 1.5, -1.5, 0)


def step(x: numpy.ndarray) -> numpy.ndarray:
    # A quad high, and back to nothing in a gentle slope.
    return numpy.where(x > 40, numpy.maximum(3 - (x - 40) / 10, 0), 0)


def straight(x: float, length: float, start: float = 0.0) -> Line:
    y = numpy.linspace(start, start + length, 50)
    return Line(numpy.stack((numpy.full_like(y, x), y, numpy.zeros_like(y)), axis=1))


def test_strong_corners_of_a_cube_are_its_edges():
    box = cube(60)

    corners = strong_corners(box, 0.1)

    assert sum(line.length for line in corners) == pytest.approx(24, rel=0.25)
    for line in corners:
        assert numpy.median(numpy.sort(numpy.abs(line.points), axis=1)[:, 1:]) > 0.9


def test_strong_corners_leave_out_a_scratch():
    assert strong_corners(marked_sheet(groove, 10), QUAD) == []


def test_strong_corners_keep_a_groove_too_long_for_a_scratch():
    assert strong_corners(marked_sheet(groove, 20), QUAD)


def test_strong_corners_keep_the_rim_of_a_plate_as_short_as_a_scratch():
    rims = strong_corners(marked_sheet(step, 15), QUAD)

    beside = [numpy.abs(line.points[:, 0] - 40) < QUAD for line in rims]
    assert max(near.sum() for near in beside) > 20


def test_strong_corners_of_a_smooth_sheet_are_none():
    assert strong_corners(marked_sheet(numpy.zeros_like, 10), QUAD) == []


def test_nearness_goes_from_one_at_the_lines_to_nothing():
    points = numpy.array([(x, 5.0, 0) for x in (0, 1, 1.5, 2, 9)])

    near = nearness(points, [straight(0, 10)], 1.0, 1.0, 2.0)

    assert near == pytest.approx([1, 1, 0.5, 0, 0], abs=1e-3)
    assert (nearness(points, [], 1.0, 1.0, 2.0) == 0).all()
