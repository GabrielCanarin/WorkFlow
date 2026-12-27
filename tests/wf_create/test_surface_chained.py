import numpy
import pytest
from thin_tube import rim_at

from wf_create.services.polylines import Line
from wf_create.services.surface_chained import chained

pytestmark = pytest.mark.blender

QUAD = 1.0


def straight(start: float, end: float, beside: float = 0.0) -> Line:
    x = numpy.linspace(start, end, 60)
    return Line(numpy.stack((x, numpy.full_like(x, beside), numpy.zeros_like(x)), axis=1))


@pytest.mark.parametrize("start", [18.0, 24.0], ids=["beside", "after_a_gap"])
@pytest.mark.parametrize("turned", [False, True])
def test_chained_goes_on_along_the_next_piece(start, turned):
    onward = straight(start, 50, 0.5)
    if turned:
        onward = Line(onward.points[::-1])

    (made,) = chained([straight(0, 20), onward], QUAD)

    assert numpy.sort(made.points[[0, -1], 0]) == pytest.approx((0, 50))
    assert made.length == pytest.approx(50, abs=1)


def test_chained_closes_a_ring_whose_ends_run_beside_each_other():
    whole = 10 * rim_at(0.0).points
    over = whole[:150], numpy.concatenate((whole[140:-1], whole[:12])) * 1.05

    (made,) = chained([Line(piece) for piece in over], QUAD)

    assert made.closed
    assert (made.points[0] == made.points[-1]).all()
    assert made.length == pytest.approx(20 * numpy.pi, rel=0.05)


def test_chained_leaves_what_turns_away_or_is_far():
    across = Line(straight(0, 20).points[:, [1, 0, 2]] + (21, 0, 0))
    far = straight(40, 60)

    assert len(chained([straight(0, 20), across, far], QUAD)) == 3
