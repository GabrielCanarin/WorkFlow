import numpy
import pytest
from test_surface_squares import sheet

from wf_create.services.surface_smooth import smoothed_quads

pytestmark = pytest.mark.blender


def rough_sheet() -> tuple[numpy.ndarray, numpy.ndarray]:
    points, quads = sheet(12)
    points[:, 2] = numpy.random.default_rng(0).uniform(-0.1, 0.1, len(points))
    return points, quads


def test_smoothed_quads_takes_the_bumps_out():
    points, quads = rough_sheet()
    inside = ((points[:, :2] > 2) & (points[:, :2] < 10)).all(axis=1)

    smooth = smoothed_quads(points, quads, 1.0)

    halfway = smoothed_quads(points, quads, 0.5)
    assert smooth[inside, 2].std() < 0.5 * points[inside, 2].std()
    assert smooth[inside, 2].std() < halfway[inside, 2].std() < points[inside, 2].std()


def test_smoothed_quads_at_zero_changes_nothing():
    points, quads = rough_sheet()

    assert smoothed_quads(points, quads, 0.0) is points


def test_smoothed_quads_keeps_borders_and_hard_edges():
    # A roof: the ridge turns by 90 degrees.
    points, quads = sheet(12)
    points[:, 2] = -numpy.abs(points[:, 0] - 6)

    smooth = smoothed_quads(points, quads, 1.0)

    assert smooth == pytest.approx(points)


def test_smoothed_quads_keeps_the_size_of_a_round_shape():
    around, along = 40, 20
    turn, tall = numpy.meshgrid(numpy.arange(around), numpy.arange(along), indexing="ij")
    angle = turn.ravel() / around * numpy.pi * 2
    points = numpy.stack((numpy.cos(angle), numpy.sin(angle), tall.ravel() * 0.15), axis=1)
    index = numpy.arange(around * along).reshape(around, along)
    beside = numpy.roll(index, -1, axis=0)
    corners = index[:, :-1], beside[:, :-1], beside[:, 1:], index[:, 1:]
    quads = numpy.stack([corner.ravel() for corner in corners], axis=1)

    smooth = smoothed_quads(points, quads, 1.0)

    assert numpy.hypot(smooth[:, 0], smooth[:, 1]).min() > 0.97
