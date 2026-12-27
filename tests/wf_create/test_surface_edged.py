import numpy
import pytest
from quad_sheets import walls_of
from thin_tube import rim_at, thin_tube

from wf_create.services.surface_edged import edged
from wf_create.services.surface_fit import folded_vertices

pytestmark = pytest.mark.blender

AROUND, ALONG = 40, 14


def test_edged_puts_one_row_all_along_the_rim():
    points, quads = thin_tube(AROUND, ALONG)
    walls = walls_of(*thin_tube(200, 40))
    top = numpy.arange(AROUND) + ALONG * AROUND
    worn = points.copy()
    worn[top, 2] -= 0.05 * (1 + numpy.sin(1.7 * numpy.arange(AROUND)))

    made = edged(worn, quads, [rim_at(2.0)], walls, lambda moved: moved)

    assert made[top, 2] == pytest.approx(2, abs=0.01)
    assert not folded_vertices(made, quads).any()


def test_edged_leaves_the_rows_far_from_a_rim():
    points, quads = thin_tube(AROUND, 30)
    walls = walls_of(*thin_tube(200, 40))

    made = edged(points, quads, [rim_at(2.0)], walls, lambda moved: moved)

    far = points[:, 2] < 1.2
    assert (made[far] == points[far]).all()


def test_edged_without_a_row_beside_the_rim_changes_nothing():
    points, quads = thin_tube(AROUND, ALONG)
    walls = walls_of(points, quads)

    made = edged(points, quads, [rim_at(5.0)], walls, lambda moved: moved)

    assert (made == points).all()


def test_edged_goes_on_along_the_rim_where_the_quads_end_far_from_it():
    # On that stretch the way around the other side of the tube looks shorter.
    points, quads = thin_tube(AROUND, ALONG)
    walls = walls_of(*thin_tube(200, 40))
    top = numpy.arange(AROUND) + ALONG * AROUND
    worn = points.copy()
    low = (numpy.arange(3, 13)[:, None] + AROUND * numpy.arange(ALONG - 2, ALONG + 3)).ravel()
    worn[low, 2] -= 0.25

    made = edged(worn, quads, [rim_at(2.0)], walls, lambda moved: moved)

    assert made[top, 2] == pytest.approx(2, abs=0.03)
