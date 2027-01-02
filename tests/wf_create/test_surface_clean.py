import bpy
import numpy
import pytest
from surface_shapes import block_with_hole, cube, cylinder, flat, tunnels

from wf_create.services.surface_clean import cleaned, mended
from wf_create.services.surface_seal import is_shredded
from wf_create.services.surface_topology import Surface, counted_edges, face_normals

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


def test_cleaned_leaves_no_pocket_behind_a_gap_it_closes(clean_scene):
    points, triangles = cleaned(*bottle(), 0.2, clean_scene)

    middle = numpy.linalg.norm(points[:, :2], axis=1) < 0.7
    assert not (middle & (points[:, 2] > 0.3) & (points[:, 2] < 1.7)).any()
    assert numpy.unique(triangles).size == len(points)


def bottle() -> tuple[numpy.ndarray, numpy.ndarray]:
    # Solid but for a room inside, which opens to the top through a narrow neck.
    around, here = 32, numpy.arange(32)
    turns, ahead = here * numpy.pi / 16, (here + 1) % around
    outline = [(1, 0), (1, 2), (0.05, 2), (0.05, 1.5), (0.6, 1.5), (0.6, 0.5)]
    rings = [
        numpy.stack((wide * numpy.cos(turns), wide * numpy.sin(turns), 0 * turns + up), axis=1)
        for wide, up in outline
    ]
    points = numpy.concatenate((*rings, [(0, 0, 0), (0, 0, 0.5)]))
    floor, last = len(points) - 2, around * (len(rings) - 1)
    sides = [
        low + numpy.stack(corners, axis=1)
        for low in range(0, last, around)
        for corners in (
            (here, ahead, ahead + around),
            (here, ahead + around, here + around),
        )
    ]
    caps = [
        numpy.stack((ahead, here, 0 * here + floor), axis=1),
        numpy.stack((last + here, last + ahead, 0 * here + floor + 1), axis=1),
    ]
    return points, numpy.concatenate((*sides, *caps))


def test_cleaned_leaves_an_open_sheet_alone_and_nothing_behind(clean_scene):
    pipe, box = cylinder(), cube()

    points, triangles = cleaned(pipe.points, pipe.triangles, 0.1, clean_scene)
    cleaned(box.points, box.triangles, 0.2, clean_scene)

    assert points is pipe.points
    assert triangles is pipe.triangles
    assert not bpy.data.objects
    assert not bpy.data.meshes
    assert not bpy.data.node_groups


def test_cleaned_sheet_of_large_triangles_gets_small_ones(clean_scene):
    points, triangles = flat(3, 3)

    points, triangles = cleaned(points, triangles, 0.2, clean_scene)

    ends = points[counted_edges(triangles)[0]]
    assert numpy.linalg.norm(ends[:, 0] - ends[:, 1], axis=1).max() <= 0.3
    assert face_normals(points, triangles)[1].sum() == pytest.approx(9)


def test_cleaned_says_when_there_is_no_surface(clean_scene):
    with pytest.raises(ValueError, match="no surface"):
        cleaned(numpy.zeros((3, 3)), numpy.array([(0, 1, 2)]), 0.0, clean_scene)


def test_mended_is_only_what_came_in_shreds(clean_scene):
    block = block_with_hole(2)
    points = numpy.concatenate(
        [block.points + numpy.array((0, 0, 2.0 * copy)) for copy in range(101)]
    )
    many = numpy.concatenate([block.triangles + len(block.points) * copy for copy in range(101)])

    whole, triangles = mended(points, many, 2.5, clean_scene)

    assert not is_shredded(len(whole), triangles, counted_edges(triangles)[0])
    assert mended(block.points, block.triangles, 2.5, clean_scene) is None
    assert mended(points, many[200:], 0.1, clean_scene) is None
