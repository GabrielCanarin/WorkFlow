import itertools
from dataclasses import replace

import numpy
import pytest
from quad_doubles import needs_engine
from reflow_sleeves import level_row, neck
from reflow_tubes import COLUMNS, ROWS, bottle, shape_of

from wf_create.reflow.limbs.faces import Faces
from wf_create.reflow.limbs.find import limbs_of
from wf_create.reflow.limbs.sleeve import sleeve_of
from wf_create.reflow.limbs.terrain import Terrain
from wf_create.reflow.quad_mesh import edge_uses

pytestmark = [pytest.mark.blender, needs_engine]


def test_sleeve_of_a_neck_is_a_tube_between_two_borders():
    sleeve = neck()

    along = sleeve.chart.along
    assert along[sleeve.near] == pytest.approx(numpy.zeros(len(sleeve.near)))
    assert along[sleeve.far] == pytest.approx(numpy.full(len(sleeve.far), sleeve.length))
    open_sides = numpy.bincount(edge_uses(sleeve.quads)[1])[1]
    assert open_sides == len(sleeve.near) + len(sleeve.far)


def test_sleeve_is_measured_in_quads_along_and_round():
    sleeve = neck()
    heights = sleeve.chart.points[:, 2]
    straight = (heights > 2) & (heights < ROWS - 2)

    slope, _ = numpy.polyfit(heights[straight], sleeve.chart.along[straight], 1)
    # The near border is the one at the top, where the field starts.
    assert slope == pytest.approx(-1, rel=0.07)
    assert numpy.median(sleeve.girths) == pytest.approx(COLUMNS, rel=0.02)


def test_sleeve_turns_once_round_with_one_jump():
    sleeve = neck()
    row = level_row(sleeve, 10.0)

    sides = list(itertools.pairwise([*row, row[0]]))
    steps = [
        sleeve.chart.turn[end] + sleeve.chart.jumps.get((start, end), 0) - sleeve.chart.turn[start]
        for start, end in sides
    ]
    assert abs(sum(steps)) == pytest.approx(1)
    assert numpy.abs(steps) == pytest.approx(numpy.full(COLUMNS, 1 / COLUMNS), abs=2e-3)


def test_sleeve_is_the_same_whatever_the_size_of_the_shape():
    one = neck()
    other = neck(0.01)

    assert other is not None
    assert other.chosen.tolist() == one.chosen.tolist()


def test_places_at_finds_the_place_on_the_surface():
    sleeve = neck()
    some = numpy.arange(COLUMNS, 5 * COLUMNS)

    places = sleeve.chart.places_at(
        numpy.stack((sleeve.chart.along[some], sleeve.chart.turn[some]), axis=1)
    )

    assert places == pytest.approx(sleeve.chart.points[some], abs=1e-6)


def test_between_two_rows_are_the_quads_that_lie_there():
    sleeve = neck()

    inside = sleeve.between(level_row(sleeve, 8.0), level_row(sleeve, 12.0))

    heights = sleeve.chart.points[sleeve.quads[inside]].mean(axis=1)[:, 2]
    assert len(inside) == 4 * COLUMNS
    assert 8 < heights.min() < heights.max() < 12


def test_between_rows_that_meet_is_nothing():
    sleeve = neck()
    row = level_row(sleeve, 8.0)

    assert sleeve.between(row, row) is None


def test_sleeve_of_a_limb_far_from_every_quad_is_none():
    mesh = bottle()
    (limb,) = limbs_of(Terrain.of_quads(mesh), 1.0)
    away = replace(limb, middles=limb.middles + 100)

    assert sleeve_of(shape_of(mesh), mesh, Faces(mesh.quads), away) is None


def test_faces_connected_puts_the_largest_part_first():
    faces = Faces(bottle().quads)
    row = [quad for quad in range(len(faces.rows)) if quad % 7 == 0]

    parts = faces.connected(row)

    assert sorted(quad for part in parts for quad in part) == row
    assert [len(part) for part in parts] == sorted(map(len, parts), reverse=True)
