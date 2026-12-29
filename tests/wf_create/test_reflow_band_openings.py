import numpy
import pytest
from quad_doubles import needs_engine
from reflow_posts import COLUMNS, QUAD, part_of, post

from wf_create.reflow.tubes.bands import bands
from wf_create.reflow.tubes.openings import cleared
from wf_create.reflow.tubes.profiles import turned_bodies
from wf_create.reflow.tubes.sheet import Sheet

pytestmark = [pytest.mark.blender, needs_engine]

SHORTEST = 12


def region_of(mesh, *, peg=False):
    band = max(bands(turned_bodies(part_of(post(4, peg=peg))), QUAD, SHORTEST), key=len)
    return cleared(Sheet(mesh), band, QUAD, SHORTEST)


@pytest.fixture(scope="module")
def pegged():
    return region_of(post(peg=True, lean=0.4), peg=True)


def test_cleared_takes_the_quads_of_the_band():
    region = region_of(post())

    heights = region.sheet.middles[region.inside, 2]
    assert heights.min() > 1 - QUAD
    # The wall and the top.
    assert region.inside.sum() > 30 * COLUMNS + COLUMNS


def test_cleared_ends_a_band_in_a_level_row():
    region = region_of(post())

    (foot,) = region.openings

    heights = region.sheet.mesh.points[foot.row, 2]
    assert foot.whole
    assert len(foot.row) == COLUMNS
    assert numpy.ptp(heights) == pytest.approx(0, abs=1e-6)


def test_cleared_finds_the_row_round_what_stands_on_the_band(pegged):
    (peg,) = (each for each in pegged.openings if not each.whole)

    # The foot of the peg has five quads to a side.
    assert peg.is_joint()
    assert len(peg.row) == 20
    assert peg.span < 75


def test_cleared_gives_up_a_band_that_nothing_lies_on():
    band = max(bands(turned_bodies(part_of(post(4))), QUAD, SHORTEST), key=len)
    mesh = post()
    mesh.points[:, 0] += 10

    assert cleared(Sheet(mesh), band, QUAD, SHORTEST) is None
