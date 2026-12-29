import numpy
import pytest
from quad_doubles import needs_engine
from reflow_rings import MIDDLE, QUAD, form_on, sheet
from reflow_shapes import boss

from wf_create.reflow.guides.form import Kind
from wf_create.reflow.rings.charts import RayChart, SideView
from wf_create.services.surface_topology import triangle_tree

pytestmark = [pytest.mark.blender, needs_engine]

PLACES = numpy.array([(0, 2), (3, 1), (-4, 5), (2, -7.0)]) * QUAD


def ray_chart(profile) -> RayChart:
    shape, _ = sheet(profile)
    return RayChart(shape.nearest, form_on(shape, Kind.SOFT, 3), QUAD, reach=12)


def side_view(profile) -> SideView:
    shape, _ = sheet(profile)
    walls = triangle_tree(shape.points, shape.triangles)
    return SideView(walls, form_on(shape, Kind.BUSY, 3), QUAD)


def test_ray_chart_leads_back_to_the_same_place():
    chart = ray_chart(boss)

    back, near = chart.flat(chart.at(PLACES))

    assert near.all()
    assert back == pytest.approx(PLACES, abs=0.1 * QUAD)


def test_ray_chart_is_as_long_as_the_way_over_the_surface():
    chart = ray_chart(boss)

    places = chart.at(numpy.array([(0, 6.0), (0, 8.0)]) * QUAD)

    # Down from the boss on the way.
    assert numpy.linalg.norm(places[:, :2] - MIDDLE, axis=1).max() < 7.5 * QUAD
    assert numpy.linalg.norm(places[1] - places[0]) == pytest.approx(2 * QUAD, rel=0.02)


def test_ray_chart_tells_what_lies_too_far_away():
    chart = ray_chart(numpy.zeros_like)

    _, near = chart.flat(numpy.array([(MIDDLE, MIDDLE + QUAD, 0), (2.0, 2.0, 0)]))

    assert near.tolist() == [True, False]


def test_side_view_leads_back_to_the_same_place():
    view = side_view(boss)

    places = view.at(PLACES)

    assert view.flat(places) == pytest.approx(PLACES, abs=1e-3)
    assert places[0, 2] > places[2, 2]
