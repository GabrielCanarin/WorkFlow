import math

import numpy
import pytest
from surface_shapes import flat

from wf_create.services.surface_soften import softened
from wf_create.services.surface_topology import Surface

pytestmark = pytest.mark.blender


def wavy(length: float) -> Surface:
    points, triangles = flat(60, 60)
    points[:, 2] = 0.3 * numpy.sin(points[:, 0] * math.tau / length)
    return Surface.of(points, triangles)


def height_left(surface: Surface, waves: numpy.ndarray, place: numpy.ndarray) -> float:
    inside = (numpy.abs(surface.points[:, :2] - 30) < 20).all(axis=1) & place
    soft = softened(surface, waves)
    return float(numpy.abs(soft[inside, 2]).max() / numpy.abs(surface.points[inside, 2]).max())


@pytest.mark.parametrize(("length", "least", "most"), [(5.0, 0.0, 0.1), (30.0, 0.9, 1.01)])
def test_softened_takes_out_only_what_is_shorter_than_the_waves(length, least, most):
    surface = wavy(length)

    left = height_left(surface, numpy.full(len(surface.points), 12.0), True)

    assert least <= left <= most


def test_softened_keeps_more_where_the_waves_are_shorter():
    surface = wavy(6.0)
    near = surface.points[:, 0] < 30
    waves = numpy.where(near, 2.0, 12.0)

    kept = height_left(surface, waves, surface.points[:, 0] < 25)
    gone = height_left(surface, waves, surface.points[:, 0] > 35)

    assert kept > 0.9
    assert gone < 0.2


def test_softened_leaves_an_open_border_where_it_is():
    surface = wavy(5.0)
    border = numpy.unique(surface.edges.border)

    soft = softened(surface, numpy.full(len(surface.points), 12.0))

    assert (soft[border] == surface.points[border]).all()
