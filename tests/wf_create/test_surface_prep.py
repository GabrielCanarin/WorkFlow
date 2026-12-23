import bpy
import numpy
import pytest
from surface_shapes import block_with_hole, tunnels
from test_surface_fit import dome, grid

from wf_create.services.surface_prep import prepare_surface

pytestmark = pytest.mark.blender


def loose_triangles(side: int) -> tuple[numpy.ndarray, numpy.ndarray]:
    # No two triangles share a vertex, like a mesh whose vertices were split along seams.
    points, quads = grid(side)
    triangles = numpy.concatenate((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))
    return dome(points)[triangles].reshape(-1, 3), numpy.arange(triangles.size).reshape(-1, 3)


def test_prepare_surface_welds_split_vertices(clean_scene):
    points, triangles = prepare_surface(
        *loose_triangles(10), 0.06, clean_scene, limit=33_000, largest_hole=8
    )

    assert len(points) == 11 * 11
    assert len(triangles) == 200


def test_prepare_surface_drops_triangles_with_repeated_corners(clean_scene):
    points, quads = grid(1)
    triangles = numpy.array([quads[0, :3], quads[0, [0, 2, 3]], (0, 0, 1)])

    _, kept = prepare_surface(points, triangles, 0.06, clean_scene, limit=33_000, largest_hole=8)

    assert len(kept) == 2


def test_prepare_surface_reduces_a_large_mesh_and_leaves_nothing_behind(clean_scene):
    points, triangles = prepare_surface(
        *loose_triangles(300), 0.06, clean_scene, limit=20_000, largest_hole=8
    )

    assert len(triangles) == pytest.approx(20_000, rel=0.02)
    assert points.min(axis=0) == pytest.approx((-1, -1, 0), abs=1e-3)
    assert points.max(axis=0) == pytest.approx((1, 1, 0.3), abs=1e-3)
    assert not bpy.data.objects
    assert not bpy.data.meshes


def test_prepare_surface_without_a_surface_raises(clean_scene):
    with pytest.raises(ValueError, match="no surface"):
        prepare_surface(
            numpy.zeros((3, 3)),
            numpy.array([(0, 1, 2)]),
            0.06,
            clean_scene,
            limit=20_000,
            largest_hole=8,
        )


@pytest.mark.parametrize(("largest", "left"), [(0.0, 1), (12.0, 0)])
def test_prepare_surface_closes_only_the_holes_asked_for(clean_scene, largest, left):
    # 24 quads around a hole of 6.
    block = block_with_hole(2)

    points, triangles = prepare_surface(
        block.points, block.triangles, 1.0, clean_scene, limit=20_000, largest_hole=largest
    )

    assert tunnels(points, triangles) == left
