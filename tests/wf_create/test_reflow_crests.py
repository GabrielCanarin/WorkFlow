import numpy
import pytest
from quad_doubles import needs_engine
from reflow_shapes import QUAD, SIDE, folded, raised

from wf_create.reflow.guides.crests import Crest, crest_lines, joined

pytestmark = [pytest.mark.blender, needs_engine]


def test_crest_lines_follow_a_round_border():
    quad, radius = 6.0, 3.0

    (crest,) = crest_lines(*folded(radius), quad, 6)

    top = radius * numpy.sin(numpy.pi / 4)
    assert crest.points[:, 0] == pytest.approx(top, abs=0.2 * quad)
    assert crest.points[:, 2] == pytest.approx(top - radius, abs=0.2 * quad)
    assert numpy.ptp(crest.points[:, 1]) > 0.8 * SIDE
    assert not crest.closed


def test_crest_lines_leave_a_wide_bend_alone():
    assert crest_lines(*folded(12.0), 6.0, 6) == []


def test_crest_lines_find_nothing_on_a_flat_sheet():
    assert crest_lines(*raised(numpy.zeros_like), QUAD, 6) == []


def straight(start: float, end: float, y: float = 0.0) -> Crest:
    x = numpy.linspace(start, end, 12)
    points = numpy.stack((x, numpy.full_like(x, y), numpy.zeros_like(x)), axis=1)
    return Crest(points, x, closed=False)


@pytest.mark.parametrize("turned", [False, True])
def test_joined_closes_a_small_gap_between_lines_that_go_on(turned):
    second = straight(14, 11) if turned else straight(11, 14)

    (line,) = joined([straight(0, 10), second], 1.0)

    assert line.points[:, 0].tolist() == sorted(line.points[:, 0])
    assert len(line.points) == len(line.bends) == 24
    assert numpy.array_equal(line.bends, line.points[:, 0])


@pytest.mark.parametrize(
    "other",
    [
        straight(11.5, 14),
        straight(10, 14, 1.0),
        Crest(straight(11, 14).points, numpy.ones(12), True),
    ],
)
def test_joined_leaves_lines_apart_that_do_not_meet(other):
    assert len(joined([straight(0, 10), other], 1.0)) == 2
