import numpy
import pytest
from quad_doubles import needs_engine
from reflow_blocks import SIDE, two_sheets, with_one_through
from reflow_tubes import capsule, cube, moved, shape_of

from wf_create.reflow.rows.walls import Push, ShapeWalls, Walls

pytestmark = [pytest.mark.blender, needs_engine]


def test_crossings_of_a_cube_are_none():
    mesh = cube()

    assert len(Walls(mesh.quads).crossings(mesh.points)) == 0


def test_crossings_finds_walls_that_go_through_each_other():
    mesh = two_sheets(0.5)

    pairs = Walls(mesh.quads).crossings(with_one_through(mesh))

    assert len(pairs)
    assert (pairs[:, 0] < SIDE * SIDE).all() and (pairs[:, 1] >= SIDE * SIDE).all()


def test_crossings_finds_every_pair_of_a_crumpled_mesh():
    # Quads that all go through one place: far more pairs than quads.
    count = 80
    turn = numpy.pi * numpy.arange(count) / count
    way = numpy.stack((numpy.cos(turn), numpy.sin(turn), numpy.zeros(count)), axis=1)
    up = numpy.array([0, 0, 1])
    points = numpy.stack((-way - up, way - up, way + up, -way + up), axis=1).reshape(-1, 3)
    quads = numpy.arange(4 * count).reshape(-1, 4)

    pairs = Walls(quads).crossings(points)

    assert len(pairs) == count * (count - 1) // 2


def test_kept_takes_back_what_crosses():
    mesh = two_sheets(0.5)
    walls = Walls(mesh.quads)

    points = walls.kept(mesh.points, with_one_through(mesh))

    assert len(walls.crossings(points)) == 0


def test_kept_lets_other_moves_be():
    mesh = two_sheets(0.5)
    lifted = moved(mesh, (0, 0, 0.3)).points

    points = Walls(mesh.quads).kept(mesh.points, lifted)

    assert points.tolist() == lifted.tolist()


def test_pushed_apart_takes_two_walls_off_each_other():
    mesh = two_sheets(0.5)
    walls = Walls(mesh.quads)

    points, left = walls.pushed_apart(with_one_through(mesh), None, Push(quad=1, farthest=1))

    assert left == 0
    assert len(walls.crossings(points)) == 0


def test_facing_finds_the_wall_that_looks_the_same_way():
    # From just under the upper wall, which is the nearest to both.
    walls = ShapeWalls(shape_of(two_sheets(0.5)).nearest)
    places = numpy.array([[3.2, 3.1, -0.1], [3.2, 3.1, -0.1], [3.2, 3.1, 9]])
    ways = numpy.array([[0, 0, 1.0], [0, 0, -1], [0, 0, 1]])

    found, normals, away = walls.facing(places, ways, 1.0)

    assert found[:2, 2] == pytest.approx([0, -0.5])
    assert normals[:2, 2] == pytest.approx([1, -1])
    assert away == pytest.approx([0.1, 0.4, -1])


def test_thickness_is_the_way_to_the_wall_behind():
    walls = ShapeWalls(shape_of(two_sheets(0.5)).nearest)

    thickness = walls.thickness(
        numpy.array([[3.2, 3.1, 0]]), numpy.array([[0, 0, 1.0]]), within=3, skip=0.01
    )

    assert thickness == pytest.approx([0.5], abs=1e-6)


def test_walls_of_a_capsule_do_not_cross_after_a_small_shake():
    mesh = capsule()
    shaken = mesh.points + numpy.random.default_rng(0).normal(0, 0.05, mesh.points.shape)

    assert len(Walls(mesh.quads).crossings(shaken)) == 0
