import numpy
import pytest
from quad_doubles import needs_engine
from reflow_posts import QUAD, TOP, part_of, post

from wf_create.reflow.tubes.axes import Axis
from wf_create.reflow.tubes.bands import bands
from wf_create.reflow.tubes.profiles import TURNS, Profile, turned_bodies

pytestmark = [pytest.mark.blender, needs_engine]


def wall(long: int = 160) -> Profile:
    # Straight up, a quarter of a quad from place to place.
    heights = numpy.arange(long) * QUAD / 4
    ways = numpy.eye(3)
    return Profile(
        Axis(ways[2], numpy.zeros(3), ways[0], ways[1]),
        numpy.stack((numpy.ones(long), heights), axis=1),
        numpy.tile([1.0, 0.0], (long, 1)),
        numpy.zeros((long, 2)),
        numpy.ones((long, len(TURNS)), dtype=bool),
        QUAD / 4,
    )


def test_bands_goes_from_the_foot_of_a_post_to_the_middle_of_its_top():
    part = part_of(post(4, peg=True))

    band = max(bands(turned_bodies(part), QUAD, 12), key=len)

    assert band.capped == (False, True)
    assert band.points[-1] + (0, band.axis.place[2]) == pytest.approx([0, TOP], abs=0.05)
    assert band.points[0, 1] + band.axis.place[2] == pytest.approx(1, abs=QUAD)


def test_bands_stops_at_what_winds_round():
    body = wall()
    body.there[60:80, :12] = False

    found = bands([body], QUAD, 12)

    assert [len(band) for band in found] == [60, 80]


def test_bands_passes_over_what_only_stands_there():
    body = wall()
    body.there[60:80, :6] = False

    found = bands([body], QUAD, 12)

    assert [len(band) for band in found] == [160]


def test_bands_takes_the_same_place_once():
    assert len(bands([wall(), wall()], QUAD, 12)) == 1


def test_bands_leaves_out_what_is_too_short():
    assert bands([wall(40)], QUAD, 12) == []
