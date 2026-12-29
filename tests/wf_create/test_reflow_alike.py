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


def test_exactly_alike_leaves_what_has_no_clear_image():
    mesh = sheet()
    lone = mesh.points.copy()
    lone[0] += [0.0, -0.9, 0.0]

    after = exactly_alike(QuadMesh(lone, mesh.quads), Plane(0, 0.0))

    assert (after.points[0] == lone[0]).all()


def test_exactly_alike_never_folds_what_was_not_folded():
    mesh, plane = sheet(), Plane(0, 0.0)
    random = numpy.random.default_rng(3)
    shaken = QuadMesh(mesh.points + random.uniform(-0.3, 0.3, mesh.points.shape), mesh.quads)

    after = exactly_alike(shaken, plane)

    before = folded_vertices(shaken.points, mesh.quads)
    assert not (folded_vertices(after.points, mesh.quads) & ~before).any()
