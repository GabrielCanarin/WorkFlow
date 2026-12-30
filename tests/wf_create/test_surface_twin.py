import math

import numpy
import pytest
from near_twins import egg, egg_ring, on_the_knob, ring_with_a_knob
from surface_shapes import flat, ring

from wf_create.core.mirror import Plane
from wf_create.services.surface_topology import Surface
from wf_create.services.surface_twin import _within, carried_over, without_counterpart

pytestmark = pytest.mark.blender

MIRROR = Plane(0, 0.0)


def quad_of(surface: Surface, count: int = 2_000) -> float:
    return math.sqrt(surface.areas.sum() / count)


def test_without_counterpart_finds_a_knob_and_the_place_opposite():
    surface = ring_with_a_knob()

    apart = without_counterpart(surface, MIRROR, quad_of(surface))

    moved = numpy.linalg.norm(surface.points - egg_ring().points, axis=1) > 0.05
    x = surface.points[:, 0]
    assert apart[moved].all()
    assert not apart[~on_the_knob(surface.points)].any()
    assert apart[x < 0].sum() == pytest.approx(apart[x > 0].sum(), rel=0.25)


@pytest.mark.parametrize("lean", [0.0, 0.06])
def test_without_counterpart_lets_a_side_that_only_leans_be(lean):
    surface = ring()
    points = surface.points.copy()
    points[:, 2] += lean * numpy.maximum(points[:, 0], 0) ** 2
    leaning = Surface.of(points, surface.triangles)

    assert not without_counterpart(leaning, MIRROR, quad_of(leaning)).any()


def test_carried_over_brings_the_part_to_the_finer_surface():
    surface, copy = ring_with_a_knob(), ring(48, 24)
    copy = Surface.of(egg(copy.points), copy.triangles)
    chosen = on_the_knob(copy.points)
    # A place alone is a speck.
    chosen[numpy.flatnonzero(~chosen)[0]] = True

    apart = carried_over(chosen, copy.points, surface, quad_of(surface))

    assert (apart == on_the_knob(surface.points)).mean() > 0.97
    assert not apart[numpy.linalg.norm(surface.points - copy.points[0], axis=1) < 0.05].any()


def test_without_counterpart_takes_a_single_triangle():
    triangle = Surface.of(
        numpy.array([(-1.0, 0, 0), (1, 0, 0), (0, 0, 1)]), numpy.array([(0, 1, 2)])
    )

    assert not without_counterpart(triangle, MIRROR, 0.1).any()


def test_within_comes_to_an_end_with_a_point_that_has_no_place():
    points, triangles = flat(8, 8)
    points[10] = numpy.nan
    chosen = numpy.zeros(len(points), dtype=bool)
    chosen[60] = True

    with numpy.errstate(invalid="ignore"):
        near = _within(Surface.of(points, triangles), chosen, reach=1.5)

    assert len(near) == len(points)
