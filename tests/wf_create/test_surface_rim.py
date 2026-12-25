import math

import numpy
import pytest

from wf_create.services.surface_rim import monotonic, on_loop, places_at

pytestmark = pytest.mark.blender


def circle(count: int, radius: float = 1.0) -> numpy.ndarray:
    turn = numpy.arange(count) * math.tau / count
    return numpy.stack((numpy.cos(turn), numpy.sin(turn), 0 * turn), axis=1) * radius


def test_on_loop_tells_where_along_it_and_how_far():
    square = numpy.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], dtype=float)

    way, away = on_loop(numpy.array([(0.25, -0.5, 0), (0, 0.5, 0)]), square)

    assert way == pytest.approx([0.25, 3.5])
    assert away == pytest.approx([0.5, 0])


def test_places_at_goes_back_to_the_first_after_the_last():
    square = numpy.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], dtype=float)

    assert places_at(square, numpy.array((3.5, 4.0))).tolist() == [[0, 0.5, 0], [0, 0, 0]]


def test_monotonic_never_goes_back_nor_leaves_two_places_together():
    # Part of the outline folds back over itself, and part of it is all in one spot.
    outline = circle(60, 1.1)
    outline[[20, 22]] = outline[[22, 20]]
    outline[40:46] = outline[43]

    way = monotonic(outline, circle(24))

    room = numpy.diff(way, append=way[:1] + 24)
    assert room.min() > 0.25 * 24 / 60
    assert numpy.linalg.norm(places_at(circle(24), way) - circle(60), axis=1).max() < 0.35
