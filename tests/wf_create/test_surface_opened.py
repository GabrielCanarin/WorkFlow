import numpy
import pytest
from quad_sheets import quad_sheet, walls_of

from wf_create.services.surface_fit import folded_vertices
from wf_create.services.surface_opened import opened

pytestmark = pytest.mark.blender

ACROSS = 16


def folded_sheet():
    points, quads = quad_sheet(ACROSS, ACROSS)
    middle = 8 * (ACROSS + 1) + 8
    folded = points.copy()
    folded[middle, 0] += 1.3
    return points, folded, quads


def test_opened_lays_a_folded_patch_out_again_on_the_surface():
    points, folded, quads = folded_sheet()

    made = opened(folded, quads, walls_of(points, quads))

    far = numpy.linalg.norm(points[:, :2] - 8, axis=1) > 3
    assert folded_vertices(folded, quads).any()
    assert not folded_vertices(made, quads).any()
    assert (made[far] == points[far]).all()
    assert made[:, 2] == pytest.approx(0)


def test_opened_without_folds_changes_nothing():
    points, _, quads = folded_sheet()

    assert opened(points, quads, walls_of(points, quads)) is points


def test_opened_refuses_a_patch_that_leaves_the_end_of_a_wall_behind():
    # Opened, the peak would sink into the sheet around it.
    points, _, quads = folded_sheet()
    middle, beside = 8 * (ACROSS + 1) + 8, 8 * (ACROSS + 1) + 9
    peak = points.copy()
    peak[middle, 2], peak[beside, 2] = 6, 6
    peak[middle, 1] += 1.2

    made = opened(peak, quads, walls_of(points, quads))

    assert folded_vertices(peak, quads).any()
    assert (made[[middle, beside]] == peak[[middle, beside]]).all()
