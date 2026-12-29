import math

import numpy
import pytest
from quad_doubles import needs_engine
from reflow_tubes import COLUMNS, ROWS, moved, open_tube, together

from wf_create.reflow.limbs.terrain import Terrain, girth
from wf_create.reflow.quad_mesh import QuadMesh

pytestmark = [pytest.mark.blender, needs_engine]

# The length of a row round the tube, whose columns are straight.
ROUND = COLUMNS * 2 * COLUMNS / math.tau * math.sin(math.pi / COLUMNS)


def sheet(side: int) -> QuadMesh:
    x, y = numpy.meshgrid(numpy.arange(side + 1), numpy.arange(side + 1), indexing="ij")
    points = numpy.stack((x.ravel(), y.ravel(), numpy.zeros(x.size)), axis=1).astype(float)
    corner = (numpy.arange(side)[:, None] * (side + 1) + numpy.arange(side)).ravel()
    return QuadMesh(points, corner[:, None] + [0, side + 1, side + 2, 1])


def test_distances_go_along_edges_and_across_quads():
    away = Terrain.of_quads(sheet(6)).distances([0])

    assert away[[6, 48, 9]] == pytest.approx([6, 6 * math.sqrt(2), math.sqrt(2) + 1])


def test_distances_beyond_the_limit_are_not_followed():
    away = Terrain.of_quads(sheet(6)).distances([0], 2.5)

    assert away[2] == pytest.approx(2)
    assert not numpy.isfinite(away[6])


def test_smooth_field_rises_evenly_between_two_held_borders():
    tube = open_tube()
    height = tube.points[:, 2]
    held = (height == 0) | (height == ROWS)

    field = Terrain.of_quads(tube).smooth_field(numpy.where(held, height, 5.0), ~held)

    assert field == pytest.approx(height, abs=1e-4)


def test_outflow_of_a_tube_is_its_girth_over_its_length():
    tube = open_tube()
    height = tube.points[:, 2]

    flow = Terrain.of_quads(tube).outflow(height / ROWS, height == 0)

    # Even the diagonal of a square carries a little.
    assert flow == pytest.approx(ROUND / ROWS, rel=0.06)


def test_level_lines_go_round_each_tube_once():
    both = together(open_tube(), moved(open_tube(), (10, 0, 0)))

    lines = Terrain.of_quads(both).level_lines.at(both.points[:, 2], 7.25)

    assert len(lines) == 2
    assert numpy.concatenate(lines)[:, 2] == pytest.approx(7.25)
    assert [girth(line) for line in lines] == pytest.approx([ROUND, ROUND])


def test_level_lines_of_a_level_that_is_not_reached_are_none():
    tube = open_tube()

    assert Terrain.of_quads(tube).level_lines.at(tube.points[:, 2], ROWS + 1) == []


def test_level_lines_need_a_value_for_every_place():
    lines = Terrain.of_quads(open_tube()).level_lines

    with pytest.raises(ValueError, match="3 values"):
        lines.at(numpy.zeros(3), 0.5)
