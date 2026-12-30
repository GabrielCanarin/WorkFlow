import numpy
import pytest
from quad_doubles import needs_engine
from reflow_tubes import capsule, dented, moved, shape_of, together

from wf_create.reflow.mates import mates
from wf_create.reflow.quad_mesh import QuadMesh
from wf_create.reflow.rows.twins import twins_of, with_better_side
from wf_create.reflow.shape import Shape

pytestmark = [pytest.mark.blender, needs_engine]


def test_mates_without_a_mirror_are_none():
    mesh = capsule()

    assert set(mates(mesh, shape_of(mesh), 1.0)) == {-1}


def test_mates_lie_on_the_other_side():
    mesh = capsule()
    shape = shape_of(mesh, mirror=0.0)

    found = mates(mesh, shape, 1.0)

    assert (found >= 0).all()
    assert (found[found] == numpy.arange(len(found))).all()
    assert mesh.points[found] == pytest.approx(shape.mirrored(mesh.points), abs=1e-9)


def test_mates_beside_a_mirror_that_is_not_at_nought():
    mesh = moved(capsule(), (7, 0, 0))
    shape = shape_of(mesh, mirror=7.0)

    assert (mates(mesh, shape, 1.0) >= 0).all()


def test_mates_near_a_place_without_an_equal_are_none():
    mesh = capsule()
    whole = shape_of(mesh, mirror=0.0)
    shape = Shape(
        points=whole.points,
        triangles=whole.triangles,
        quad=whole.quad,
        guides=[],
        mirror=0.0,
        unlike=mesh.points[mesh.points[:, 2] > 20],
    )

    found = mates(mesh, shape, 1.0)

    assert (found[mesh.points[:, 2] > 22] < 0).all()
    assert (found[mesh.points[:, 2] < 10] >= 0).all()


def test_mates_of_two_loose_pieces_find_each_other():
    left, right = moved(capsule(), (-10, 0, 0)), moved(capsule(), (10, 0, 0))
    mesh = together(left, right)

    found = mates(mesh, shape_of(mesh, mirror=0.0), 1.0)

    count = len(left.points)
    assert (found[:count] >= count).all()


def test_with_better_side_copies_the_good_patch_over_the_bad_one():
    good = capsule()
    bad_points = good.points.copy()
    # One vertex on the left is far off its place, and nothing else.
    off = int(numpy.linalg.norm(good.points - [-2.54, 0, 12], axis=1).argmin())
    bad_points[off] += [0, 0.6, 0.4]
    mesh, shape = QuadMesh(bad_points, good.quads), shape_of(good, mirror=0.0)
    twins = twins_of(mesh, shape, 1.0)
    alone = twins.quads.copy()
    around = (mesh.quads == off).any(axis=1) | (mesh.quads == twins.vertices[off]).any(axis=1)
    alone[around] = -1

    after = with_better_side(mesh, type(twins)(twins.vertices, alone), shape)

    assert len(after.quads) == len(mesh.quads)
    away = numpy.linalg.norm(after.points - good.points[off], axis=1)
    assert away.min() < 1e-6


def test_with_better_side_without_odd_patches_gives_the_mesh_back():
    mesh = dented(capsule(), [])
    shape = shape_of(mesh, mirror=0.0)

    assert with_better_side(mesh, twins_of(mesh, shape, 1.0), shape) is mesh
