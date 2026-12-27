import numpy
import pytest
from quad_sheets import quad_sheet, walls_of

from wf_create.services.polylines import Line, point_tree, resampled
from wf_create.services.surface_fit import folded_vertices
from wf_create.services.surface_grid import Grid
from wf_create.services.surface_settle import arranged, unspoiled
from wf_create.services.surface_topology import surface_edges

pytestmark = pytest.mark.blender

NOTHING = numpy.zeros(21 * 21, dtype=bool)


def moved_to(points, quads, shape, *, seats=None, kept=NOTHING):
    grid = Grid.of(quads, len(points))
    return arranged(points, grid, seats or {}, kept, walls_of(shape, quads), lambda moved: moved)


def shaken(points, quads):
    border = numpy.unique(surface_edges(quads).border)
    shift = numpy.random.default_rng(1).uniform(-0.25, 0.25, points.shape) * (1, 1, 0)
    shift[border] = 0
    return points + shift


def test_arranged_puts_a_row_on_its_line():
    points, quads = quad_sheet(20, 20)
    line = resampled(Line(numpy.array([(10.4, 0.0, 0.0), (10.4, 20.0, 0.0)])), 0.1)
    inside = (points[:, 0] == 10) & (points[:, 1] > 0) & (points[:, 1] < 20)
    seats = dict.fromkeys(numpy.flatnonzero(inside).tolist(), point_tree(line.points))

    laid = moved_to(points, quads, points, seats=seats)

    assert laid[inside, 0] == pytest.approx(10.4, abs=0.01)
    assert not folded_vertices(laid, quads).any()


def test_arranged_straightens_the_rows_and_moves_no_border():
    flat, quads = quad_sheet(20, 20)
    points = shaken(flat, quads)
    border = numpy.unique(surface_edges(quads).border)

    laid = moved_to(points, quads, flat)

    assert numpy.abs(laid - flat).max() < 0.3 * numpy.abs(points - flat).max()
    assert (laid[border] == flat[border]).all()


def test_arranged_leaves_what_is_kept():
    flat, quads = quad_sheet(20, 20)
    points = shaken(flat, quads)
    kept = flat[:, 0] == 10

    laid = moved_to(points, quads, flat, kept=kept)

    assert (laid[kept] == points[kept]).all()


def test_unspoiled_takes_back_the_move_that_folds_a_quad():
    points, quads = quad_sheet(12, 12)
    moved = points.copy()
    middle, far = 6 * 13 + 6, 2 * 13 + 2
    moved[middle, 0] += 1.4
    moved[far, 0] += 0.2

    made = unspoiled(points, moved, quads)

    assert folded_vertices(moved, quads).any()
    assert not folded_vertices(made, quads).any()
    assert made[far] == pytest.approx(moved[far])
