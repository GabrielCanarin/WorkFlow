import numpy
import pytest
from quad_doubles import needs_engine
from quad_sheets import quad_sheet
from reflow_tubes import COLUMNS, capsule, moved, open_tube, shape_of, together, with_a_hole

from wf_create.reflow.quad_mesh import QuadMesh, edge_uses
from wf_create.reflow.rows import mouths
from wf_create.reflow.rows.close import borders_of, closed
from wf_create.reflow.rows.mouths import openings, without_openings

pytestmark = [pytest.mark.blender, needs_engine]

NO_BORDER = numpy.zeros((0, 3))


def open_edges(mesh: QuadMesh) -> int:
    return int((edge_uses(mesh.quads)[1] != 2).sum())


def filled(mesh: QuadMesh, border: numpy.ndarray = NO_BORDER) -> QuadMesh:
    return without_openings(mesh, border, 1.0, shape_of(capsule()).nearest)


def test_openings_of_a_closed_mesh_are_none():
    assert openings(capsule(), NO_BORDER, 1.0) == []


def test_openings_leaves_out_the_borders_of_the_shape():
    tube = with_a_hole(open_tube(), 90, 12.5)

    found = openings(tube, borders_of(shape_of(open_tube())), 1.0)

    assert [len(ring) for ring in found] == [4]


def test_without_openings_gives_a_closed_mesh_back():
    mesh = capsule()

    assert filled(mesh) is mesh


def test_without_openings_fills_a_hole_with_the_quad_that_was_there():
    mesh = with_a_hole(capsule(), 90, 12.5)

    after = filled(mesh)

    assert len(after.quads) == len(capsule().quads)
    assert open_edges(after) == 0


def test_without_openings_joins_two_odd_ones_with_a_row_before_it_fills_them():
    tube = open_tube(columns=COLUMNS - 1)

    after = filled(tube)

    assert open_edges(after) == 0


def test_without_openings_ends_when_a_row_leaves_two_odd_ones_odd(monkeypatch):
    rows = []

    def no_better(mesh, way):
        rows.append(way)
        assert len(rows) < 9, "it goes on without an end"
        return mesh, {}

    monkeypatch.setattr(mouths, "with_row", no_better)
    tube = open_tube(columns=COLUMNS - 1)

    after = filled(tube)

    assert len(after.quads) == len(tube.quads)


def test_without_openings_joins_the_two_walls_of_a_plate_without_edges():
    points, quads = quad_sheet(6, 6)
    above = QuadMesh(points, quads)
    below = moved(QuadMesh(points, quads[:, ::-1]), (0, 0, -0.4))

    after = filled(together(above, below))

    assert len(after.quads) == 2 * 36 + 24
    assert open_edges(after) == 0


def test_closed_keeps_the_ends_of_an_open_tube_open():
    tube = open_tube()

    after = closed(shape_of(tube), with_a_hole(tube, 90, 12.5))

    assert len(after.quads) == len(tube.quads)
    assert open_edges(after) == 2 * COLUMNS
