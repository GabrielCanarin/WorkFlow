import numpy
import pytest
from quad_doubles import needs_engine
from reflow_tubes import COLUMNS, RADIUS, ROWS, bottle, mirrored, moved, shape_of, together, turned

from wf_create.reflow.limbs.find import limbs_of, with_twins
from wf_create.reflow.limbs.terrain import Terrain

pytestmark = [pytest.mark.blender, needs_engine]

ASIDE = (12, 0, 0)


def two_bottles():
    one = moved(bottle(), ASIDE)
    return together(one, mirrored(one))


def test_limbs_of_a_bottle_are_its_neck():
    (limb,) = limbs_of(Terrain.of_quads(bottle()), 1.0)

    assert limb.girth == pytest.approx(COLUMNS, rel=0.02)
    assert limb.length > ROWS - 4
    assert limb.middles[:, :2] == pytest.approx(0, abs=0.1)
    assert -1 < limb.middles[:, 2].min() < limb.middles[:, 2].max() < ROWS + RADIUS


def test_limbs_of_a_ball_are_none():
    assert limbs_of(Terrain.of_quads(turned([(RADIUS, 0), (RADIUS, 1)])), 1.0) == []


def test_limbs_too_thin_for_a_tube_of_quads_are_none():
    assert limbs_of(Terrain.of_quads(bottle()), 2.0) == []


@pytest.mark.parametrize("seen", [1, 2])
def test_with_twins_puts_the_limb_across_beside_each_one(seen):
    mesh = two_bottles()
    terrain = Terrain.of_quads(mesh)
    limbs = limbs_of(terrain, 1.0)[:seen]

    ((limb, twin),) = with_twins(limbs, terrain, shape_of(mesh, mirror=0.0))

    assert numpy.abs(limb.middle[0]) == pytest.approx(12, abs=0.1)
    assert twin.middle == pytest.approx(limb.middle * [-1, 1, 1], abs=1)


def test_with_twins_leaves_a_limb_without_one_alone():
    mesh = moved(bottle(), ASIDE)
    terrain = Terrain.of_quads(mesh)
    limbs = limbs_of(terrain, 1.0)

    assert with_twins(limbs, terrain, shape_of(mesh, mirror=0.0)) == [(limbs[0],)]
