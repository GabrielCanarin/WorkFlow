import numpy
import pytest
from quad_doubles import needs_engine
from reflow_tubes import COLUMNS, ROWS, capsule

from wf_create.reflow.limbs.terrain import Terrain
from wf_create.reflow.limbs.walks import LevelLoop, Walk, ends_of, walk_from, walks

pytestmark = [pytest.mark.blender, needs_engine]


def test_ends_of_a_long_shape_are_the_tops_of_both_domes():
    shape = capsule()

    ends = ends_of(Terrain.of_quads(shape), 1.0)

    height = shape.points[:, 2]
    assert sorted(height[ends]) == [height.min(), height.max()]


def test_walk_measures_a_tube_with_a_loop_for_each_quad_of_way():
    shape = capsule()
    end = int(shape.points[:, 2].argmin())

    walk = walk_from(Terrain.of_quads(shape), end, 1.0)

    inside = [loop for loop in walk.loops if 2 < loop.middle[2] < ROWS - 2]
    assert [loop.girth for loop in inside] == pytest.approx([COLUMNS] * len(inside), rel=0.02)
    rises = numpy.diff([loop.middle[2] for loop in inside])
    assert rises == pytest.approx(numpy.ones(len(inside) - 1), abs=0.1)
    assert all(loop.beside == 0 for loop in inside)


def test_walks_start_from_every_end():
    terrain = Terrain.of_quads(capsule())

    assert [walk.end for walk in walks(terrain, 1.0)] == ends_of(terrain, 1.0)


def test_stretches_end_where_the_loops_do_not_go_on():
    girths = [5, 5, 5, 9, 9, 2]
    loops = [LevelLoop(0.1 * i, i, girth, numpy.zeros(3), 0) for i, girth in enumerate(girths)]

    stretches = Walk(0, numpy.zeros(1), loops).stretches(
        lambda seen: seen[-1].girth == seen[-2].girth
    )

    assert list(stretches) == [(0, 2), (3, 4), (5, 5)]
