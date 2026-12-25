import bpy
import numpy
import pytest
from surface_shapes import block_with_hole, cube, cylinder, tunnels

from wf_create.services.surface_clean import cleaned
from wf_create.services.surface_topology import Surface

pytestmark = pytest.mark.blender


@pytest.mark.parametrize(("quad", "left"), [(2.0, 1), (3.0, 0)])
def test_cleaned_closes_only_the_gaps_narrower_than_a_quad(clean_scene, quad, left):
    block = block_with_hole(2)

    points, triangles = cleaned(block.points, block.triangles, quad, clean_scene)

    assert tunnels(points, triangles) == left


def test_cleaned_keeps_the_shape_and_its_corners(clean_scene):
    box = cube()

    points, triangles = cleaned(box.points, box.triangles, 0.1, clean_scene)

    assert numpy.abs(points).max(axis=1) == pytest.approx(1, abs=0.012)
    assert (points.max(axis=0) - points.min(axis=0)) == pytest.approx((2, 2, 2), abs=0.005)
    assert not len(Surface.of(points, triangles).edges.border)


def test_cleaned_keeps_a_sheet_thinner_than_a_voxel(clean_scene):
    box = cube()

    points, _ = cleaned(box.points * (1, 1, 0.01), box.triangles, 0.2, clean_scene)

    assert (points.max(axis=0) - points.min(axis=0))[:2] == pytest.approx((2, 2), abs=0.1)
    middle = (numpy.abs(points[:, :2]) < 0.8).all(axis=1)
    assert numpy.abs(points[middle, 2]) == pytest.approx(0.01, abs=0.005)


def test_cleaned_takes_out_the_walls_inside_another(clean_scene):
    # Two boxes pushed into each other, as when a model is made of parts.
    box = cube()
    points = numpy.concatenate((box.points, box.points * 0.5 + (0.9, 0.1, 0.1)))
    triangles = numpy.concatenate((box.triangles, box.triangles + len(box.points)))

    points, _ = cleaned(points, triangles, 0.1, clean_scene)

    assert not (numpy.abs(points) < 0.9).all(axis=1).any()


def test_cleaned_leaves_an_open_sheet_alone_and_nothing_behind(clean_scene):
    pipe, box = cylinder(), cube()

    points, triangles = cleaned(pipe.points, pipe.triangles, 0.1, clean_scene)
    cleaned(box.points, box.triangles, 0.2, clean_scene)

    assert points is pipe.points
    assert triangles is pipe.triangles
    assert not bpy.data.objects
    assert not bpy.data.meshes
    assert not bpy.data.node_groups


def test_cleaned_says_when_there_is_no_surface(clean_scene):
    with pytest.raises(ValueError, match="no surface"):
        cleaned(numpy.zeros((3, 3)), numpy.array([(0, 1, 2)]), 0.0, clean_scene)
