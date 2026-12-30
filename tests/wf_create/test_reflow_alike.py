import numpy
import pytest
from quad_sheets import quad_sheet
from surface_shapes import cube

from wf_create.core.mirror import Plane
from wf_create.reflow.alike import exactly_alike, with_other_sides
from wf_create.reflow.quad_mesh import QuadMesh, edge_uses
from wf_create.services.polylines import point_tree, reflected
from wf_create.services.surface_fit import folded_vertices


@pytest.mark.parametrize("planes", [(Plane(0, 0.0),), (Plane(0, 0.0, -1), Plane(2, 0.0))])
def test_with_other_sides_makes_a_closed_shape_alike_across_every_plane(planes):
    box = cube(6)
    # One side has a dent the kept one has not.
    points = box.points.copy()
    points[(points[:, 0] * planes[0].side < -0.9) & (numpy.abs(points[:, 1]) < 0.5), 0] *= 0.5

    points, triangles = with_other_sides(points, box.triangles, planes)

    assert (edge_uses(triangles)[1] == 2).all()
    for plane in planes:
        away = point_tree(points).nearest(reflected(points, plane))[1]
        assert away.max() < 1e-9
    assert numpy.ptp(points, axis=0) == pytest.approx((2, 2, 2))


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
