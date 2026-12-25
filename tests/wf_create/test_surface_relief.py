import numpy
import pytest
from surface_shapes import cube, flat

from wf_create.services.surface_relief import with_relief, without_relief
from wf_create.services.surface_topology import Surface

pytestmark = pytest.mark.blender

WIDTH = 6.0


def ground(height):
    points, triangles = flat(48, 48)
    points[:, 2] = height(points)
    return Surface.of(points, triangles)


def test_without_relief_takes_a_wire_off_a_wall():
    surface = ground(lambda points: 1.0 * (numpy.abs(points[:, 0] - 24) <= 1))

    plain = without_relief(surface, WIDTH).points

    inside = (numpy.abs(surface.points[:, :2] - 24) < 16).all(axis=1)
    assert numpy.ptp(surface.points[inside, 2]) == 1
    assert numpy.ptp(plain[inside, 2]) < 0.3


def test_without_relief_keeps_a_step():
    surface = ground(lambda points: 6.0 * (points[:, 0] > 24))

    plain = without_relief(surface, WIDTH).points

    middle = numpy.abs(plain[:, 1] - 24) < 10
    low, high = plain[middle & (plain[:, 0] < 16), 2], plain[middle & (plain[:, 0] > 33), 2]
    assert high.min() - low.max() > 5


def test_without_relief_keeps_the_corners_of_a_box():
    box = cube()

    plain = without_relief(box, 0.24).points

    assert numpy.abs(plain - box.points).max() < 0.02


def test_with_relief_brings_every_place_back():
    surface = ground(lambda points: 1.0 * (numpy.abs(points[:, 0] - 24) <= 1))
    plain = without_relief(surface, WIDTH).points

    back = with_relief(plain, plain, surface.triangles, surface.points)

    assert back == pytest.approx(surface.points, abs=1e-3)


def test_with_relief_leaves_alone_what_never_changed():
    points, triangles = flat(4, 4)
    places = numpy.array([(1.3, 2.2, 0.5), (3.0, 3.0, -0.2)])

    assert with_relief(places, points, triangles, points) == pytest.approx(places)


def test_without_relief_leaves_a_sheet_with_a_very_dense_corner():
    # A patch of 5,000 triangles inside the width of the relief, on a sheet of two.
    points, triangles = flat(50, 50)
    points = numpy.concatenate((points / 100, [(0, 0, 0), (90, 0, 0), (90, 90, 0), (0, 90, 0)]))
    sheet = numpy.array([(0, 1, 2), (0, 2, 3)]) + len(points) - 4
    surface = Surface.of(points, numpy.concatenate((triangles, sheet)))

    assert without_relief(surface, WIDTH) is surface
