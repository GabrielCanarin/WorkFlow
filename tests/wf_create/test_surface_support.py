import numpy
import pytest
from quad_sheets import quad_sheet

from wf_create.core.mirror import Plane
from wf_create.services.surface_grid import Grid
from wf_create.services.surface_matched import Row
from wf_create.services.surface_mirror import Seam
from wf_create.services.surface_support import Supported, rungs, split_at
from wf_create.services.surface_topology import counted_edges

pytestmark = pytest.mark.blender

ACROSS = 20


def sheet_with(*rows: Row, planes=()) -> Supported:
    points, quads = quad_sheet(ACROSS, ACROSS)
    return Supported(points, quads, Seam.of(points, quads, planes), list(rows))


def row_at(place: int, axis: int = 0, line: int = 0) -> Row:
    points, _ = quad_sheet(ACROSS, ACROSS)
    return Row(line, numpy.flatnonzero(points[:, axis] == place).tolist())


def split_beside(mesh: Supported, place: float, axis: int = 0) -> Supported:
    # The row of quads right after `place`, a quarter of the way from there.
    grid = Grid.of(mesh.quads, len(mesh.points))
    ends = mesh.points[grid.pairs][:, :, axis]
    rung = numpy.flatnonzero((ends.min(axis=1) == place) & (ends.max(axis=1) == place + 1))
    shares = numpy.where(ends[:, 0] < ends[:, 1], 0.25, 0.75)
    return split_at(mesh, grid, int(grid.row[rung[0]]), shares)


def test_rungs_are_the_edges_across_the_quads_beside_a_row():
    sheet = sheet_with(row_at(10))
    grid = Grid.of(sheet.quads, len(sheet.points))

    across, starts = rungs(grid, sheet.rows)

    ends = sheet.points[grid.pairs[across]][:, :, 0]
    assert across.sum() == 2 * (ACROSS + 1)
    assert (ends[starts[across]] == 10).all()
    assert (ends[~starts[across]] != 10).all()


def test_split_at_divides_the_whole_row():
    made = split_beside(sheet_with(row_at(10)), 10)

    beside = numpy.unique(made.points[:, 0])
    assert len(made.quads) == ACROSS * (ACROSS + 1)
    assert beside[(beside > 9) & (beside < 12)] == pytest.approx([10, 10.25, 11])


def test_split_at_both_ways_adds_no_vertex_where_rows_meet_unevenly():
    made = split_beside(split_beside(sheet_with(), 10), 5, axis=1)

    pairs, uses = counted_edges(made.quads)
    inside = numpy.ones(len(made.points), dtype=bool)
    inside[pairs[uses == 1]] = False
    assert len(made.quads) == (ACROSS + 1) ** 2
    assert (numpy.bincount(pairs.ravel())[inside] == 4).all()


def test_split_at_gives_the_rows_the_vertices_that_split_them():
    made = split_beside(sheet_with(row_at(5, axis=1)), 10)

    row = made.points[made.rows[0].vertices]
    assert len(row) == ACROSS + 2
    assert (row[:, 1] == 5).all()
    assert numpy.diff(row[:, 0]).min() > 0


def test_split_at_keeps_the_seam_of_a_mirror():
    made = split_beside(sheet_with(planes=[Plane(1, 0.0)]), 10)

    assert (made.seam.on[:, 0] == (made.points[:, 1] == 0)).all()
