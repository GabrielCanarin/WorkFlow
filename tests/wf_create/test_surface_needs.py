import math

import numpy
import pytest

from wf_create.core.mirror import Plane
from wf_create.services.surface_mirror import Seam
from wf_create.services.surface_needs import quads_beside, quads_needed

pytestmark = pytest.mark.blender

DENSE = 3_000


def ring(tube, planes=(), size=1.0):
    around, across = 160, 48
    turn, tilt = numpy.meshgrid(numpy.arange(around), numpy.arange(across), indexing="ij")
    turns, tilts = turn * math.tau / around, tilt * math.tau / across
    out = 1 + tube * numpy.cos(tilts)
    points = numpy.stack(
        (out * numpy.cos(turns), out * numpy.sin(turns), tube * numpy.sin(tilts)), axis=2
    ).reshape(-1, 3)
    place = turn * across + tilt
    right, up = numpy.roll(place, -1, axis=0), numpy.roll(place, -1, axis=1)
    corner = numpy.roll(right, -1, axis=1)
    triangles = numpy.stack((place, right, corner, place, corner, up), axis=2).reshape(-1, 3)
    if planes:
        # Half of the quads around, whose ends lie on the plane of Y.
        triangles = triangles[(points[triangles][:, :, 1].mean(axis=1) > 0)]
        used, triangles = numpy.unique(triangles, return_inverse=True)
        points, triangles = points[used], triangles.reshape(-1, 3)
    return size * points, triangles


def needed(points, triangles, planes=()):
    dense = DENSE // 2 ** len(planes)
    return quads_needed(points, triangles, dense, Seam.of(points, triangles, planes))


def test_quads_needed_grow_with_the_bends_and_not_with_the_size():
    thick = needed(*ring(0.4))
    thin = needed(*ring(0.1))

    assert thin > 1.5 * thick
    assert needed(*ring(0.1, size=50.0)) == pytest.approx(thin, abs=1)


def test_quads_needed_for_one_side_are_half_of_the_whole():
    planes = (Plane(1, 0.0, 1),)

    assert needed(*ring(0.1, planes), planes) == pytest.approx(needed(*ring(0.1)) / 2, rel=0.05)


def test_quads_beside_adds_quads_for_the_part_near_a_line():
    points, triangles = ring(0.3)

    nothing = quads_beside(points, triangles, numpy.zeros(0), DENSE, 500)
    half = quads_beside(points, triangles, (points[:, 0] > 0).astype(float), DENSE, 500)
    whole = quads_beside(points, triangles, numpy.ones(len(points)), DENSE, 500)

    assert nothing == 500
    assert 500 < half < whole < DENSE
    assert half == pytest.approx((nothing + whole) / 2, rel=0.03)
