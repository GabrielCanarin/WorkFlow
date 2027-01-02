import bpy
import numpy
import pytest
from surface_shapes import block_with_hole, ring, tunnels
from test_surface_fit import dome, grid

from wf_create.services.surface_gaps import border_loops
from wf_create.services.surface_prep import prepare_part, prepare_surface

pytestmark = pytest.mark.blender


def loose_triangles(side: int) -> tuple[numpy.ndarray, numpy.ndarray]:
    # No two triangles share a vertex, like a mesh whose vertices were split along seams.
    points, quads = grid(side)
    triangles = numpy.concatenate((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))
    return dome(points)[triangles].reshape(-1, 3), numpy.arange(triangles.size).reshape(-1, 3)


def test_prepare_surface_welds_split_vertices(clean_scene):
    points, triangles = prepare_surface(*loose_triangles(10), 0.06, clean_scene, limit=33_000)

    assert len(points) == 11 * 11
    assert len(triangles) == 200


def test_prepare_surface_drops_triangles_with_repeated_corners(clean_scene):
    points, quads = grid(1)
    triangles = numpy.array([quads[0, :3], quads[0, [0, 2, 3]], (0, 0, 1)])

    _, kept = prepare_surface(points, triangles, 0.06, clean_scene, limit=33_000)

    assert len(kept) == 2


def test_prepare_surface_reduces_a_large_mesh_and_leaves_nothing_behind(clean_scene):
    points, triangles = prepare_surface(*loose_triangles(300), 0.06, clean_scene, limit=20_000)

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
        )


@pytest.mark.parametrize(("quad", "left"), [(1.0, 1), (1.5, 0)])
def test_prepare_surface_closes_only_the_tears_a_quad_would_miss(clean_scene, quad, left):
    # 24 quads around a hole of 6.
    block = block_with_hole(2)

    points, triangles = prepare_surface(
        block.points, block.triangles, quad, clean_scene, limit=20_000
    )

    assert tunnels(points, triangles) == left


@pytest.mark.parametrize(("prepare", "missing"), [(prepare_surface, 0), (prepare_part, 1)])
def test_prepare_surface_closes_the_small_openings_and_prepare_part_does_not(
    clean_scene, prepare, missing
):
    whole = ring(24, 12)

    _, triangles = prepare(whole.points, whole.triangles[1:], 0.15, clean_scene, limit=33_000)

    assert len(triangles) == len(whole.triangles) - missing


def test_prepare_part_closes_the_openings_that_the_repair_makes(clean_scene):
    # A third triangle on an edge far from the opening: all those on the edge go.
    whole = ring(24, 12)
    edge = whole.triangles[300, :2]
    points = numpy.concatenate((whole.points, whole.points[edge[:1]] * 1.1))
    triangles = numpy.concatenate((whole.triangles[1:], [(*edge, len(points) - 1)]))

    points, triangles = prepare_part(points, triangles, 0.15, clean_scene, limit=33_000)

    (own,) = border_loops(triangles)
    assert sorted(points[own].tolist()) == sorted(
        whole.points[whole.triangles[0]].astype(points.dtype).tolist()
    )


def test_prepare_surface_with_a_point_that_has_no_place_says_so(clean_scene):
    points, triangles = loose_triangles(4)
    points = points.copy()
    points[3, 1] = numpy.nan

    with pytest.raises(ValueError, match="no place"):
        prepare_surface(points, triangles, 0.06, clean_scene, limit=20_000)
