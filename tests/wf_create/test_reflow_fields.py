import numpy
import pytest

from wf_create.reflow.quad_mesh import edge_uses
from wf_create.reflow.rings.fields import corners_of, field_of

LOOP = [*range(100, 114)]
FIRST = 200


@pytest.mark.parametrize("rings", [1, 2, 3])
def test_field_of_fills_the_opening_to_its_edge(rings):
    field = field_of(LOOP, rings, across=4, shift=2, first=FIRST)

    edges, uses = edge_uses(field.quads)
    border = edges[uses == 1]
    assert sorted(numpy.unique(border).tolist()) == LOOP
    assert len(border) == len(LOOP)
    assert set(uses.tolist()) == {1, 2}


def test_field_of_turns_every_quad_the_way_the_edge_runs():
    field = field_of(LOOP, 2, across=4, shift=2, first=FIRST)

    sides = numpy.stack((field.quads, numpy.roll(field.quads, -1, axis=1)), axis=2).reshape(-1, 2)
    walked = set(map(tuple, sides.tolist()))
    assert len(walked) == len(sides)
    assert set(zip(LOOP, LOOP[1:] + LOOP[:1], strict=True)) <= walked


def test_field_of_has_its_four_irregular_points_at_the_corners():
    field = field_of(LOOP, 2, across=4, shift=2, first=FIRST)

    count = numpy.bincount(field.quads.ravel())
    inside = numpy.arange(FIRST, len(count))
    corners = field.rings[-1][corners_of(4, 3, 2)]
    assert inside[count[FIRST:] == 3].tolist() == sorted(corners.tolist())
    assert set(count[numpy.setdiff1d(inside, corners)].tolist()) == {4}


def test_field_of_numbers_the_new_points_without_a_gap():
    field = field_of(LOOP, 3, across=5, shift=0, first=FIRST)

    new = numpy.unique(field.quads[field.quads >= FIRST])
    assert new.tolist() == list(range(FIRST, FIRST + 3 * len(LOOP) + 4 * 1))
    assert field.inner == 5 * 2


def test_corners_of_gives_a_row_for_every_shift():
    assert corners_of(3, 2, numpy.array([0, 8])).tolist() == [[0, 3, 5, 8], [8, 1, 3, 6]]
