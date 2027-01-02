import numpy
import pytest
from reflow_tubes import COLUMNS, open_tube

from wf_create.reflow.cuts.columns import Way, closed, opened
from wf_create.reflow.quad_mesh import QuadMesh
from wf_create.services.surface_gaps import border_loops
from wf_create.services.surface_grid import Grid

pytestmark = pytest.mark.blender


def way_into(mesh: QuadMesh, steps: int) -> tuple[Grid, Way]:
    grid = Grid.of(mesh.quads, len(mesh.points))
    return grid, Way.into(mesh, grid, border_loops(mesh.quads)[0][3], steps)


def irregular(mesh: QuadMesh) -> int:
    grid = Grid.of(mesh.quads, len(mesh.points))
    return int((grid.extra[numpy.unique(mesh.quads)] != 0).sum())


@pytest.mark.parametrize("steps", [1, 2, 3])
def test_opening_a_column_adds_two_vertices_to_the_border(steps):
    tube = open_tube()
    _, way = way_into(tube, steps)

    made = opened(tube, way)

    assert sorted(map(len, border_loops(made.quads))) == [COLUMNS, COLUMNS + 2]
    assert len(made.quads) == len(tube.quads) + 2 * steps - 1
    assert (Grid.of(made.quads, len(made.points)).uses <= 2).all()


@pytest.mark.parametrize("steps", [2, 3])
def test_closing_a_column_takes_two_vertices_from_the_border(steps):
    tube = open_tube()
    grid, way = way_into(tube, steps)

    made = closed(tube, grid, way)

    assert sorted(map(len, border_loops(made.quads))) == [COLUMNS - 2, COLUMNS]
    assert len(made.quads) == len(tube.quads) - 2 * steps + 1
    assert (Grid.of(made.quads, len(made.points)).uses <= 2).all()


def test_a_column_opened_deep_leaves_a_pair_of_irregular_vertices():
    tube = open_tube()
    _, way = way_into(tube, 3)

    assert irregular(opened(tube, way)) == 2


def test_no_way_goes_through_to_the_other_border():
    tube = open_tube()
    rows = len(tube.quads) // COLUMNS

    assert way_into(tube, rows)[1] is None
    assert way_into(tube, rows - 1)[1] is not None
