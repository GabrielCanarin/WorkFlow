import numpy
import pytest
from near_twins import egg_ring, on_the_knob, ring_with_a_knob

from wf_create.core.mirror import Plane
from wf_create.services.surface_even import evened
from wf_create.services.surface_gaps import border_loops

pytestmark = pytest.mark.blender


@pytest.mark.parametrize("side", [1, -1])
def test_evened_is_the_exact_reflection_of_one_side(side):
    surface = ring_with_a_knob()
    given = surface.points, surface.points, surface.triangles, on_the_knob(egg_ring().points, 0.5)

    shape = evened(*given, Plane(0, 0.0, side))

    kept = numpy.unique(shape.triangles[~shape.closing])
    places = {tuple(point) for point in (shape.detailed[kept] + 0.0).tolist()}
    assert {(-x + 0.0, y, z) for x, y, z in places} == places
    assert not border_loops(shape.triangles)


def test_evened_closes_the_ring_where_the_knob_was():
    surface = ring_with_a_knob()
    given = surface.points, surface.points, surface.triangles, on_the_knob(egg_ring().points, 0.5)

    shape = evened(*given, Plane(0, 0.0))

    closing = numpy.unique(shape.triangles[shape.closing])
    wall = egg_ring().tree()
    # On the tube again, but for what a calm surface cannot know about it.
    away = [wall.find_nearest(place)[3] for place in shape.points[closing].tolist()]
    assert max(away) < 0.1
    assert on_the_knob(shape.points[closing], 0.6).all()
