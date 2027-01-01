import numpy
import pytest
from reflow_shapes import straight
from reflow_tubes import RADIUS, ring_at

from wf_create.reflow.cuts.rail import Rail
from wf_create.services.polylines import Line

AROUND = 2 * numpy.pi * RADIUS


def square(side: float = 8.0) -> Line:
    corners = numpy.array([(0, 0, 0), (side, 0, 0), (side, side, 0), (0, side, 0), (0, 0, 0)])
    return Line(corners.astype(float), True)


def apart(places: numpy.ndarray) -> numpy.ndarray:
    return numpy.linalg.norm(numpy.diff(places, axis=0), axis=1)


def test_evenly_places_as_many_as_asked_as_far_from_each_other():
    places = Rail.of(ring_at(2.0), 1.0).evenly(16)

    assert len(places) == 16
    assert apart(places) == pytest.approx(apart(places).mean(), rel=0.01)


def test_evenly_on_an_open_cut_has_one_on_each_end():
    places = Rail.of(straight((0, 0, 0), (6, 0, 0)), 1.0).evenly(6)

    assert places[:, 0] == pytest.approx(numpy.arange(7), abs=0.01)


def test_evenly_has_one_on_every_sharp_corner():
    places = Rail.of(square(), 1.0).evenly(30)

    for corner in square().points:
        assert numpy.linalg.norm(places - corner, axis=1).min() < 0.02


def test_a_round_cut_has_no_corner():
    assert not len(Rail.of(ring_at(2.0), 1.0).corners)
    assert len(Rail.of(square(), 1.0).corners) == 4


def test_runs_back_tells_which_way_the_places_go():
    rail = Rail.of(ring_at(2.0), 1.0)

    along = rail.nearest(rail.evenly(16))

    assert not rail.runs_back(along)
    assert rail.runs_back(along[::-1])


def test_shared_brings_both_sides_to_the_same_places():
    rail = Rail.of(ring_at(2.0), 1.0)
    first = numpy.linspace(0, AROUND, 16, endpoint=False)
    # Starts a quarter round further, and is a little beside the first one.
    second = (first + AROUND / 4 + 0.3) % AROUND

    shifts, along = rail.shared([first, second])

    assert shifts == [0, 12]
    places = rail.at(along)
    for shift, own in zip(shifts, (first, second), strict=True):
        away = numpy.linalg.norm(rail.at(numpy.roll(own, -shift)) - places, axis=1)
        assert away.max() < 0.2


def test_shared_on_an_open_cut_keeps_the_ends():
    rail = Rail.of(straight((0, 0, 0), (6, 0, 0)), 1.0)

    shifts, along = rail.shared([numpy.array([0, 2.2, 4, 6]), numpy.array([0, 1.9, 4.4, 6.0])])

    assert shifts == [0, 0]
    assert along == pytest.approx([0, 2, 4, 6], abs=0.05)
