import numpy
import pytest
from quad_doubles import needs_engine
from reflow_blocks import block_of, cells
from reflow_tubes import shape_of

from wf_create.reflow.native import folded_points
from wf_create.reflow.quad_mesh import QuadMesh, edge_uses
from wf_create.reflow.rows.plates import plates_apart
from wf_create.reflow.rows.relaid import sheets_laid
from wf_create.reflow.rows.settled import settled
from wf_create.reflow.rows.sheet_outline import SheetPlane, SheetWalls, edge_of
from wf_create.reflow.rows.sheets import Thickness, sheets_of
from wf_create.reflow.rows.walls import Walls
from wf_create.services.surface_topology import triangle_tree

pytestmark = [pytest.mark.blender, needs_engine]

BODY = cells((-6, 6), (-3, 4), (0, 6))
FLAP = cells((-6, 6), (0, 1), (-16, 0))


def tree_of(mesh: QuadMesh):
    shape = shape_of(mesh)
    return triangle_tree(shape.points, shape.triangles)


def test_sheets_of_a_solid_block_are_none():
    mesh = block_of(BODY)

    assert sheets_of(mesh, Thickness(tree_of(mesh), 1.0)).found == []


def test_sheets_of_a_body_with_a_flap_is_the_flap():
    mesh = block_of(BODY | FLAP)

    sheets = sheets_of(mesh, Thickness(tree_of(mesh), 1.0))

    (sheet,) = sheets.found
    assert sheets.middles[sheet][:, 2].max() <= 0
    assert len(sheet) >= 2 * len(FLAP)


def test_sheets_laid_of_a_solid_block_changes_nothing():
    mesh = block_of(BODY)

    after, laid = sheets_laid(shape_of(mesh), mesh, tree_of(mesh))

    assert after is mesh
    assert laid == []


def test_sheets_laid_lays_both_walls_of_a_flap_in_the_middle_alike():
    mesh = block_of(BODY | FLAP)

    after, laid = sheets_laid(shape_of(mesh), mesh, tree_of(mesh))

    (sheet,) = laid
    front, back = after.points[sheet.front], after.points[sheet.back]
    assert (edge_uses(after.quads)[1] == 2).all()
    assert front.shape == back.shape
    assert numpy.linalg.norm(front - back, axis=2) == pytest.approx(1, abs=0.5)


def test_settled_only_moves_what_hangs():
    mesh = block_of(BODY | FLAP)
    shape = shape_of(mesh)
    laid, sheets = sheets_laid(shape, mesh, tree_of(mesh))
    shaken = laid.points + numpy.random.default_rng(0).normal(0, 0.05, laid.points.shape)

    after = settled(shape, QuadMesh(shaken, laid.quads), sheets, 1.0)

    body = laid.points[:, 2] > 0.5
    assert after.points[body].tolist() == shaken[body].tolist()
    assert not folded_points(after).any()


def test_settled_without_sheets_changes_nothing():
    mesh = block_of(BODY)

    after = settled(shape_of(mesh), mesh, [], 1.0)

    assert after.points.tolist() == mesh.points.tolist()


def test_edge_of_a_sheet_without_walls_is_none():
    points = numpy.array([[0.0, 0, 0], [3, 0, 0], [3, 3, 0]])
    plane = SheetPlane(numpy.zeros(3), *numpy.eye(3), far=30.0)
    walls = SheetWalls(plane, points, numpy.zeros((0, 3), dtype=int))

    assert edge_of(walls, points, 1.0) is None


def test_plates_apart_takes_thin_walls_off_each_other():
    mesh = block_of(FLAP)
    points = mesh.points * [1, 0.004, 1]
    # A wall that bends more than the plate is thick.
    points[mesh.points[:, 1] == 1, 1] -= 0.01 * (mesh.points[mesh.points[:, 1] == 1, 0] % 2)
    thin = QuadMesh(points, mesh.quads)

    apart = plates_apart(thin)

    walls = Walls(mesh.quads)
    assert len(walls.crossings(apart)) < len(walls.crossings(points))
