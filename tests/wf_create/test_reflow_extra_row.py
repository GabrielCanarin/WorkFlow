import numpy
import pytest
from quad_sheets import quad_sheet

from wf_create.reflow.quad_mesh import QuadMesh, edge_uses
from wf_create.reflow.rows.extra_row import both_ways, sides_of, way_across, with_row

pytestmark = pytest.mark.blender

SIDE = 6


def sheet() -> QuadMesh:
    return QuadMesh(*quad_sheet(SIDE, SIDE))


def vertex(x: int, y: int) -> int:
    return x * (SIDE + 1) + y


def inside(mesh: QuadMesh) -> numpy.ndarray:
    x, y, _ = mesh.points.T
    return (x > 0) & (x < SIDE) & (y > 0) & (y < SIDE)


def test_both_ways_of_a_closed_line_joins_its_ends():
    assert both_ways([1, 2, 3], closed=True) == both_ways([1, 2, 3]) | {(3, 1), (1, 3)}


def test_way_across_runs_straight():
    mesh = sheet()
    left = [vertex(0, y) for y in range(SIDE + 1)]
    right = [vertex(SIDE, y) for y in range(SIDE + 1)]

    way = way_across(mesh, left, right, inside(mesh))

    assert len(way) == SIDE + 1
    assert numpy.ptp(mesh.points[way][:, 1]) == 0


def test_way_across_is_none_when_nothing_is_inside():
    mesh = sheet()

    way = way_across(mesh, [vertex(0, 3)], [vertex(6, 3)], numpy.zeros(len(mesh.points), bool))

    assert way is None


def test_with_row_adds_one_quad_for_each_edge_of_the_way():
    mesh = sheet()
    way = [vertex(x, 3) for x in range(SIDE + 1)]

    after, beside = with_row(mesh, way)

    assert len(after.quads) == len(mesh.quads) + SIDE
    assert sorted(beside) == way
    assert edge_uses(after.quads)[1].max() == 2
    assert len(sides_of(after.quads)) == 4 * len(after.quads)


def test_with_row_is_none_along_an_open_border():
    mesh = sheet()
    border = [vertex(0, y) for y in range(3)]

    rows = [with_row(mesh, way) for way in (border, border[::-1])]

    assert None in rows
