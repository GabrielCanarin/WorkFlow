import math

import numpy
import pytest
from test_surface_coarse import sheet

from wf_create.services.surface_calm_rows import disorder, winding
from wf_create.services.surface_grid import Grid

pytestmark = pytest.mark.blender


def tube(climb: int, around: int = 12, along: int = 20) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Its rows are loops, or a helix that climbs so many quads each time around.
    turn, height = numpy.meshgrid(numpy.arange(around), numpy.arange(along + 1), indexing="ij")
    angle = turn * math.tau / around
    rise = height + climb * turn / around
    points = numpy.stack((numpy.cos(angle), numpy.sin(angle), rise / 2), axis=2).reshape(-1, 3)
    vertex = numpy.arange(around * (along + 1)).reshape(around, along + 1)
    quads = []
    for column in range(around):
        beside, shift = (column + 1) % around, climb if column == around - 1 else 0
        for row in range(along - shift):
            low, right = row + shift, (vertex[beside, row], vertex[beside, row + 1])
            quads.append((vertex[column, low], *right, vertex[column, low + 1]))
    used, quads = numpy.unique(numpy.array(quads), return_inverse=True)
    return points[used], quads.reshape(-1, 4)


def test_winding_of_closed_loops_is_nothing():
    points, quads = tube(0)

    assert winding(Grid.of(quads, len(points))) == 0


def test_winding_counts_the_quads_of_a_helix_twice():
    points, quads = tube(1)

    assert winding(Grid.of(quads, len(points))) > 1.8 * len(quads)


def test_disorder_of_a_tube_of_even_loops_is_nothing():
    points, quads = tube(0)

    assert disorder(points, quads) == 0


def test_disorder_grows_with_a_sudden_change_of_width():
    points, quads = sheet(8, 8)
    wider = points.copy()
    wider[:, 0] = numpy.where(points[:, 0] > numpy.median(points[:, 0]), 3, 1) * points[:, 0]

    assert disorder(wider, quads) > disorder(points, quads)
