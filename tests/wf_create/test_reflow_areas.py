import numpy
import pytest
from reflow_rings import rows

from wf_create.reflow.limbs.faces import Faces
from wf_create.reflow.rings.areas import Areas

COUNT = 8


def number(across: int, along: int) -> int:
    return across * COUNT + along


def areas_of(allowed: list[int] | None = None) -> Areas:
    mesh, may = rows(COUNT), numpy.zeros(COUNT**2, dtype=bool)
    may[slice(None) if allowed is None else allowed] = True
    return Areas(Faces(mesh.quads), len(mesh.points), may)


def block(across: range, along: range) -> list[int]:
    return [number(i, j) for i in across for j in along]


def test_grown_from_starts_with_the_area_itself():
    start = block(range(3, 5), range(3, 5))

    first = areas_of(start).grown_from(start)

    assert [sorted(area.quads) for area in first] == [start]
    assert len(first[0].loop) == 8
    assert sorted(first[0].outside) == [2, 2, 2, 2, 3, 3, 3, 3]


def test_grown_from_adds_a_whole_row_at_a_side():
    start = block(range(3, 5), range(3, 5))

    grown = areas_of(block(range(2, 5), range(3, 5))).grown_from(start)

    assert [len(area.quads) for area in grown] == [4, 6]


def test_grown_from_finds_every_block_round_the_start_once():
    start, room = block(range(3, 5), range(3, 5)), block(range(2, 6), range(2, 6))

    grown = areas_of(room).grown_from(start)

    # One row more or none at each of the four sides.
    assert len(grown) == len({area.quads for area in grown}) == 2**4


def test_grown_from_fills_an_inner_corner():
    bent = [number(3, 3), number(3, 4), number(4, 3)]

    (area, *_) = areas_of(block(range(3, 5), range(3, 5))).grown_from(bent)

    assert sorted(area.quads) == block(range(3, 5), range(3, 5))


def test_grown_from_an_inner_corner_that_may_not_be_filled_finds_nothing():
    bent = [number(3, 3), number(3, 4), number(4, 3)]

    assert areas_of(bent).grown_from(bent) == []


def test_grown_from_keeps_off_the_open_border():
    start = block(range(1, 3), range(3, 5))

    grown = areas_of().grown_from(start)

    border = set(block(range(1), range(COUNT)))
    assert grown
    assert all(border.isdisjoint(area.quads) for area in grown)


@pytest.mark.parametrize("columns", [2, 3])
def test_sides_run_from_corner_to_corner(columns):
    start = block(range(3, 3 + columns), range(3, 5))
    (area,) = areas_of(start).grown_from(start)

    sides = list(area.sides())

    assert sorted(len(side) for side in sides) == sorted([2, 2, columns, columns])
    assert [side[-1][1] for side in sides] == [side[0][0] for side in sides[1:] + sides[:1]]
