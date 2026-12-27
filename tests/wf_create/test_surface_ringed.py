import numpy
import pytest
from quad_sheets import quad_sheet

from wf_create.services.surface_grid import Grid
from wf_create.services.surface_mirror import Seam
from wf_create.services.surface_ringed import inset, outline, without_notches
from wf_create.services.surface_support import Supported
from wf_create.services.surface_topology import counted_edges

pytestmark = pytest.mark.blender

ACROSS = 30


@pytest.fixture
def sheet():
    points, quads = quad_sheet(ACROSS, ACROSS)
    return Supported(points, quads, Seam.of(points, quads, []), [])


def chosen_in(sheet, low, high):
    middles = sheet.points[sheet.quads].mean(axis=1)[:, :2]
    return ((middles > low) & (middles < high)).all(axis=1)


def test_inset_closes_a_row_around_a_patch(sheet):
    grid = Grid.of(sheet.quads, len(sheet.points))

    made = inset(sheet, grid, chosen_in(sheet, 10, 16))

    pairs, uses = counted_edges(made.quads)
    border = numpy.unique(pairs[uses == 1])
    assert len(made.quads) == len(sheet.quads) + 4 * 6
    # No vertex of the sheet itself moved, and its outline is the only border.
    assert (made.points[: len(sheet.points)] == sheet.points).all()
    assert border.max() < len(sheet.points)
    assert len(border) == 4 * ACROSS


def test_without_notches_fills_a_quad_missing_from_a_side(sheet):
    grid, whole = Grid.of(sheet.quads, len(sheet.points)), chosen_in(sheet, 10, 16)
    middles = sheet.points[sheet.quads].mean(axis=1)
    missing = (middles[:, 0] == 10.5) & (middles[:, 1] == 12.5)

    made = without_notches(grid, whole & ~missing)

    assert (made == whole).all()
    assert outline(grid, made).sum() == 4 * 6
