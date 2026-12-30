import math

import numpy
import pytest
from reflow_rings import QUAD, rows

from wf_create.reflow.rings.openings import Openings, inside

COUNT = 12
MIDDLE = COUNT * QUAD / 2


def circle(radius: float, aside: float = 0.0) -> numpy.ndarray:
    # radius and aside: in quads.
    turn = numpy.arange(48) * math.tau / 48
    ring = numpy.stack((numpy.cos(turn), numpy.sin(turn)), axis=1)
    return (ring * radius + [aside, 0]) * QUAD


def openings_of(across: numpy.ndarray | None = None) -> tuple[Openings, numpy.ndarray]:
    mesh = rows(COUNT)
    flat = mesh.points[:, :2] - MIDDLE
    middles = flat[mesh.quads].mean(axis=1) / QUAD
    return Openings(mesh.quads, numpy.arange(len(mesh.quads)), flat, across), middles


def test_inside_tells_places_within_a_bent_line():
    line = numpy.array([(0, 0), (4, 0), (4, 4), (2, 1), (0, 4.0)])

    found = inside(numpy.array([(1, 1), (2, 2), (3, 1), (5, 1.0)]), line)

    assert found.tolist() == [True, False, True, False]


def test_within_takes_the_quads_inside_the_line():
    openings, middles = openings_of()

    first, *_ = openings.within(circle(2.05))

    away = numpy.linalg.norm(middles, axis=1)
    assert set(numpy.flatnonzero(away < 2.05)) <= set(first)
    assert away[first].max() < 2.05 * 1.45


def test_within_fills_notches_less_far_out_the_second_time():
    openings, _ = openings_of()

    wide, narrow, least = (set(quads) for quads in openings.within(circle(3.2)))

    assert least <= narrow <= wide
    assert len(least) < len(wide)


def test_within_a_line_round_nothing_finds_nothing():
    openings, _ = openings_of()

    assert list(openings.within(circle(0.1))) == []


@pytest.mark.parametrize("radius", [1.6, 2.4, 3.3])
def test_within_gives_the_same_on_both_sides_of_the_middle(radius):
    across = numpy.arange(COUNT**2).reshape(COUNT, COUNT)[::-1].ravel()
    openings, _ = openings_of(across)

    for quads in openings.within(circle(radius, aside=0.4)):
        assert sorted(across[quads]) == quads.tolist()
