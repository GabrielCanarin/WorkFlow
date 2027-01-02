import numpy
import pytest
from quad_sheets import quad_sheet

from wf_create.core.mirror import Plane
from wf_create.reflow.alike import exactly_alike
from wf_create.reflow.quad_mesh import QuadMesh
from wf_create.services.polylines import point_tree, reflected
from wf_create.services.surface_fit import folded_vertices


def sheet() -> QuadMesh:
    points, quads = quad_sheet(8, 6)
    return QuadMesh(points - [4, 3, 0], quads)


def test_exactly_alike_makes_nearly_alike_sides_one_the_image_of_the_other():
    mesh, plane = sheet(), Plane(0, 0.0)
    random = numpy.random.default_rng(1)
    shaken = QuadMesh(mesh.points + random.uniform(-0.1, 0.1, mesh.points.shape), mesh.quads)

    after = exactly_alike(shaken, plane)

    kept = shaken.points[:, 0] > 0.5
    assert (after.points[kept] == shaken.points[kept]).all()
    assert point_tree(after.points).nearest(reflected(after.points, plane))[1].max() == 0
    assert (after.quads == mesh.quads).all()


def test_exactly_alike_leaves_the_points_that_are_held():
    mesh = sheet()
    held = mesh.points[:, 1] == -3
    moved = QuadMesh(mesh.points + numpy.array((0.1, 0, 0)), mesh.quads)

    after = exactly_alike(moved, Plane(0, 0.0), held)

    assert (after.points[held] == moved.points[held]).all()
    assert (after.points[~held] != moved.points[~held]).any()


def test_exactly_alike_takes_no_point_to_the_place_of_a_held_one():
    # Both of them are held, and by the quads another one is the image of the second.
    mesh, plane = sheet(), Plane(0, 0.0)
    points = mesh.points.copy()
    held, beside, across = (
        int(numpy.flatnonzero((points == place).all(axis=1))[0])
        for place in ((-4, 0, 0), (-3, 0, 0), (3, 0, 0))
    )
    points[across] = reflected(points[held], plane)
    # Folded before already, so that it is not taken back for that.
    points[beside] = (-4.3, 0.2, 0)
    marks = numpy.isin(numpy.arange(len(points)), (held, across))

    after = exactly_alike(QuadMesh(points, mesh.quads), plane, marks)

    assert (after.points[beside] == points[beside]).all()


def test_exactly_alike_leaves_a_point_whose_quad_is_not_there_on_the_other_side():
    mesh = sheet()
    middles = mesh.points[mesh.quads].mean(axis=1)
    used, quads = numpy.unique(
        mesh.quads[(middles[:, 0] < 3) | (middles[:, 1] > -2)], return_inverse=True
    )
    points = mesh.points[used]
    lone = (points == [-4, -3, 0]).all(axis=1)
    points[lone] += [-0.2, -0.1, 0.0]

    after = exactly_alike(QuadMesh(points, quads.reshape(-1, 4)), Plane(0, 0.0))

    assert (after.points[lone] == points[lone]).all()


def test_exactly_alike_goes_by_the_quads_where_another_point_is_nearer():
    # Rows a tenth as wide, as on a finger, and a few points of one side most of a row away.
    mesh = sheet()
    narrow = mesh.points * [1, 0.1, 1]
    points = narrow.copy()
    moved = (mesh.points[:, 0] == -2) & (numpy.abs(mesh.points[:, 1]) < 2)
    points[moved, 1] += 0.07

    after = exactly_alike(QuadMesh(points, mesh.quads), Plane(0, 0.0))

    assert after.points == pytest.approx(narrow)


def test_exactly_alike_never_folds_what_was_not_folded():
    mesh, plane = sheet(), Plane(0, 0.0)
    random = numpy.random.default_rng(3)
    shaken = QuadMesh(mesh.points + random.uniform(-0.3, 0.3, mesh.points.shape), mesh.quads)

    after = exactly_alike(shaken, plane)

    before = folded_vertices(shaken.points, mesh.quads)
    assert not (folded_vertices(after.points, mesh.quads) & ~before).any()
