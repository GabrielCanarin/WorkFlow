import numpy
import pytest
from surface_shapes import cube
from thin_tube import rim_at, thin_tube

from wf_create.services.polylines import Line
from wf_create.services.surface_rims import on_the_ridge, rims_of
from wf_create.services.surface_topology import Surface, halves

pytestmark = pytest.mark.blender

QUAD = 0.06


def tube() -> Surface:
    points, quads = thin_tube(300, 120)
    return Surface.of(points, halves(quads))


def pointed(places: numpy.ndarray) -> numpy.ndarray:
    return places + numpy.outer(2 * numpy.abs(places[:, 1]), (0, 0, 1))


def test_rims_of_a_thin_tube_go_around_both_of_its_ends():
    rims = rims_of(tube(), QUAD)

    assert [rim.closed for rim in rims] == [True, True]
    assert sorted(rim.points[:, 2].mean() for rim in rims) == pytest.approx((0, 2), abs=0.02)
    assert all(numpy.ptp(rim.points[:, 2]) < 0.02 for rim in rims)


def test_rims_of_a_box_are_none():
    assert not rims_of(cube(60), QUAD)


def test_on_the_ridge_brings_back_a_rim_that_slid_down_the_wall():
    (rim,) = on_the_ridge([rim_at(1.97)], tube(), QUAD)

    assert rim.closed
    assert rim.points[:, 2] == pytest.approx(2, abs=0.005)


def test_on_the_ridge_keeps_the_end_of_a_rim_that_was_cut_at_a_mirror():
    # At its lowest point, like the chin of a helmet.
    whole = tube()
    middle = whole.points[whole.triangles].mean(axis=1)
    half = whole.triangles[middle[:, 1] > 0]
    places = rim_at(2.0).points
    places = places[places[:, 1] > -1e-9][:-1]

    (rim,) = on_the_ridge([Line(pointed(places))], Surface.of(pointed(whole.points), half), QUAD)

    assert rim.points[[0, -1]] == pytest.approx(pointed(places)[[0, -1]], abs=0.005)
