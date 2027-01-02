import numpy
import pytest
import surface_shapes as shapes

from wf_create.core.mirror import Plane
from wf_create.services.cut_sides import Cut
from wf_create.services.polylines import Line
from wf_create.services.shown_parts import shown_parts
from wf_create.services.surface_topology import Surface

pytestmark = pytest.mark.blender

MIRROR = Plane(0, 0.0)


@pytest.fixture
def sheet() -> Surface:
    # Two wide, and rough on the side that is not kept.
    points, triangles = shapes.flat(40, 40)
    points = points / 20 - (1, 1, 0)
    rough = points[:, 0] < -0.1
    points[rough, 2] += numpy.random.default_rng(1).uniform(-0.1, 0.1, rough.sum())
    return Surface.of(points, triangles)


def across(at: float) -> Cut:
    return Cut(Line(numpy.linspace((at, -1, 0), (at, 1, 0), 41)))


def test_shown_parts_are_on_both_sides_of_a_mirror_though_these_differ(sheet):
    points, triangles, shades = shown_parts(
        sheet.points, sheet.triangles, [across(0.63)], [MIRROR], 500
    )

    middles = points[triangles].mean(axis=1)[:, 0]
    assert (shades[numpy.abs(middles) > 0.68] == 1).all()
    assert (shades[numpy.abs(middles) < 0.58] == 0).all()
    assert sheet.tree().nearest(points)[3].max() < 1e-6


def test_shown_parts_of_a_mesh_that_no_cut_goes_through_are_the_mesh_as_it_is(sheet):
    points, triangles, shades = shown_parts(sheet.points, sheet.triangles, [across(3)], [], 500)

    assert points is sheet.points
    assert triangles is sheet.triangles
    assert not shades.any()
