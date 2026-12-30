import itertools

import numpy
import pytest
from quad_doubles import needs_engine
from reflow_shapes import QUAD, SIDE, boss, raised

from wf_create.reflow.guides.rays import RAYS, STEP, bends_along, cheapest_ring, rays_from
from wf_create.reflow.native import NearestPlaces

pytestmark = [pytest.mark.blender, needs_engine]

MIDDLE, UP = numpy.array([SIDE / 2, SIDE / 2, 0]), numpy.array([0, 0, 1.0])


def test_rays_on_a_flat_sheet_run_straight_to_all_sides():
    walls = NearestPlaces(*raised(numpy.zeros_like))

    rays = rays_from(walls, MIDDLE, UP, QUAD, 4)

    away = numpy.linalg.norm(rays.places - MIDDLE, axis=2)
    assert away == pytest.approx(numpy.tile(numpy.arange(17) * STEP * QUAD, (RAYS, 1)))
    assert numpy.linalg.norm(rays.ways[:, 0].sum(axis=0)) == pytest.approx(0, abs=1e-9)
    assert bends_along(rays, 3) == pytest.approx(0, abs=1e-9)


def test_bends_along_tell_the_foot_of_a_boss_from_its_edge():
    points, triangles = raised(boss)
    top = numpy.array([SIDE / 2, SIDE / 2, points[:, 2].max()])

    bends = bends_along(rays_from(NearestPlaces(points, triangles), top, UP, QUAD, 8), 3)

    # Four quads out over the boss, and down its side.
    edge, foot = bends.argmin(axis=1) * STEP, bends.argmax(axis=1) * STEP
    assert bends.min(axis=1).max() < -20
    assert bends.max(axis=1).min() > 20
    assert (edge < foot).all()


def test_cheapest_ring_is_the_cheapest_of_all_closed_ways():
    prices = numpy.random.default_rng(3).random((4, 5)) * 4
    ways = [
        way
        for way in itertools.product(range(5), repeat=4)
        if 1 <= way[0] < 4 and all(abs(way[at] - way[at - 1]) <= 2 for at in range(4))
    ]

    ring = cheapest_ring(prices, 1, 4, 0.5)

    def cost(way):
        slants = sum((way[at] - way[at - 1]) ** 2 for at in range(4))
        return prices[numpy.arange(4), list(way)].sum() + 0.5 * slants

    assert cost(ring) == pytest.approx(min(map(cost, ways)))
