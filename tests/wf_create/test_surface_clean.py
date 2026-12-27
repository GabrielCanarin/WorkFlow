import bpy
import numpy
import pytest
from surface_shapes import block_with_hole, cube, cylinder, flat, tunnels

from wf_create.services.surface_clean import cleaned, with_grooves, with_shallow_notches
from wf_create.services.surface_topology import Surface, triangle_tree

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


def test_cleaned_says_when_there_is_no_surface(clean_scene):
    with pytest.raises(ValueError, match="no surface"):
        cleaned(numpy.zeros((3, 3)), numpy.array([(0, 1, 2)]), 0.0, clean_scene)


@pytest.mark.parametrize(("deep", "left"), [(0.5, 0.5), (2.0, 0.0)])
def test_with_grooves_brings_back_only_the_shallow_ones(deep, left):
    points, triangles = flat(40, 40)
    engraved = points.copy()
    groove = numpy.abs(points[:, 0] - 20) < 1.5
    engraved[groove, 2] = -deep

    shape = with_grooves(points, triangles, triangle_tree(engraved, triangles), 1.0)

    inside = groove & (points[:, 1] > 0) & (points[:, 1] < 40)
    assert shape[inside, 2] == pytest.approx(-left, abs=1e-4)
    assert (shape[~groove] == points[~groove]).all()


@pytest.mark.parametrize(("wide", "left"), [(0.6, 0.35), (8.0, 0.9)])
def test_with_shallow_notches_fills_only_the_ones_no_quad_fits_in(wide, left):
    plain = Surface.of(*flat(60, 60))
    engraved, pit = plain.points.copy(), numpy.abs(plain.points[:, 0] - 30) < wide
    engraved[pit, 2] = -1

    made = with_shallow_notches(engraved, plain, 3.0)

    deep = -made[plain.points[:, 1] == 30, 2].min()
    assert deep < left if wide < 1 else deep > left


def test_with_shallow_notches_leaves_what_stands_out():
    plain = Surface.of(*flat(40, 40))
    raised = plain.points.copy()
    raised[(plain.points[:, 0] == 20), 2] = 1

    assert (with_shallow_notches(raised, plain, 3.0) == raised).all()
