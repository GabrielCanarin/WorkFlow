import math
from dataclasses import replace

import numpy
import pytest
from reflow_rings import MIDDLE, both_sides, open_edges, rows, sheet
from reflow_shapes import QUAD, SIDE, raised, roof, straight, surface_of
from surface_shapes import cylinder, flat

from wf_create.reflow.quad_mesh import QuadMesh
from wf_create.reflow.rings.circles import circled, small_circles
from wf_create.reflow.rings.measures import shapes_of
from wf_create.reflow.shape import Shape
from wf_create.services.polylines import Line
from wf_create.services.surface_topology import outline_of

pytestmark = pytest.mark.blender

# As many quads as the sheet has.
COUNT = 40 * 40


def circle(radius: float, x: float = MIDDLE, y: float = MIDDLE, narrow: float = 1.0) -> Line:
    # radius: in quads. narrow: how much shorter it is along y.
    turn = numpy.linspace(0, math.tau, 60)
    across, along = radius * QUAD * numpy.cos(turn), narrow * radius * QUAD * numpy.sin(turn)
    return Line(numpy.stack((x + across, y + along, numpy.zeros(60)), axis=1), True)


def with_circles(shape: Shape, *circles: Line) -> Shape:
    return replace(shape, circles=list(circles))


def ring_on(mesh: QuadMesh, line: Line) -> list[int]:
    # The points round the quads inside the circle, if all of them lie on it.
    middle = line.points[:-1].mean(axis=0)
    radius = numpy.linalg.norm(line.points[0] - middle)
    away = numpy.linalg.norm(mesh.points - middle, axis=1) / radius
    inside = mesh.quads[(away[mesh.quads] < 1.03).all(axis=1)]
    outline = outline_of(inside.tolist()) if len(inside) else None
    return outline if outline and (away[outline] > 0.97).all() else []


def corners_near(mesh: QuadMesh, line: Line, rows: int = 2) -> numpy.ndarray:
    # In degrees: how far from square each corner is, of the quads up to so many rows from the
    # circle.
    middle, reach = line.points[:-1].mean(axis=0), line.length / math.tau + rows * QUAD
    corners = mesh.points[mesh.quads]
    near = numpy.linalg.norm(corners.mean(axis=1) - middle, axis=1) < reach
    return shapes_of(QuadMesh(mesh.points, mesh.quads[near]), numpy.array([[0, 0, 1.0]])).slants


def lopsided(shape: Shape, mesh: QuadMesh) -> tuple[Shape, QuadMesh]:
    # With the quads of the other side moved along by half a quad.
    shape, mesh = both_sides(shape, mesh)
    points = mesh.points.copy()
    behind = points[:, 0] < 0
    points[behind, 1] += QUAD / 2
    return shape, QuadMesh(points, mesh.quads)


def test_small_circles_are_the_closed_lines_that_no_row_has_room_to_go_round():
    small, large = circle(2), circle(8, x=90, y=90)
    straight = Line(numpy.array([(10.0, 10, 0), (10, 100, 0)]))

    circles, others = small_circles([large, small, straight], surface_of(flat(SIDE, SIDE)), COUNT)

    assert [line.length for line in circles] == [small.length]
    assert [line.length for line in others] == [large.length, straight.length]


def test_small_circles_depend_on_how_many_quads_there_are():
    circles, others = small_circles([circle(2)], surface_of(flat(SIDE, SIDE)), 9 * COUNT)

    assert circles == []
    assert len(others) == 1


def test_small_circles_leave_a_long_ring_to_the_rows():
    circles, others = small_circles([circle(2.5, narrow=0.3)], surface_of(flat(SIDE, SIDE)), COUNT)

    assert circles == []
    assert len(others) == 1


@pytest.mark.parametrize(("radius", "found"), [(0.97, 0), (0.5, 1)])
def test_small_circles_leave_one_as_wide_as_its_limb_to_the_rows(radius, found):
    limb, turn = cylinder(), numpy.linspace(0, math.tau, 60)
    across, along = radius * numpy.cos(turn), radius * numpy.sin(turn)
    line = Line(numpy.stack((numpy.sqrt(1 - across**2), across, 2 + along), axis=1), True)

    circles, _ = small_circles([line], surface_of((limb.points, limb.triangles)), 160)

    assert len(circles) == found


def test_small_circles_leave_one_round_what_stands_out_to_the_rows():
    # A steep peg, two quads high, and the same circle round a low bump.
    peg, bump = (
        surface_of(raised(lambda away, high=high: high * QUAD * numpy.exp(-((away / 1.2) ** 6))))
        for high in (2.0, 0.2)
    )

    found = [small_circles([circle(2)], surface, COUNT)[0] for surface in (peg, bump)]

    assert [len(circles) for circles in found] == [0, 1]


def test_circled_without_a_circle_is_the_same_mesh():
    shape, mesh = sheet(numpy.zeros_like)

    assert circled(shape, mesh) is mesh


@pytest.mark.parametrize("radius", [1.2, 2.0, 2.8])
def test_circled_puts_a_ring_of_edges_on_the_circle(radius):
    shape, mesh = sheet(numpy.zeros_like)
    line = circle(radius, x=MIDDLE + 1, y=MIDDLE - 1)

    after = circled(with_circles(shape, line), mesh)

    assert len(ring_on(after, line)) >= 8
    assert len(open_edges(after)) == len(open_edges(mesh))
    assert len(numpy.unique(after.quads)) == len(after.points)


@pytest.mark.parametrize("radius", [1.6, 2.4])
@pytest.mark.parametrize("aside", [(0, 0), (0.3, 0.15), (0.25, 0.5)])
def test_circled_leaves_square_quads_round_the_ring(radius, aside):
    shape, mesh = sheet(numpy.zeros_like)
    line = circle(radius, x=MIDDLE + aside[0] * QUAD, y=MIDDLE + aside[1] * QUAD)

    after = circled(with_circles(shape, line), mesh)

    slants = corners_near(after, line)
    assert ring_on(after, line)
    assert slants.max() < 38
    assert slants.mean() < 11


def test_circled_straightens_the_slanted_rows_farther_out():
    shape, mesh = sheet(numpy.zeros_like)
    off = (mesh.points - MIDDLE) / QUAD
    away = numpy.hypot(off[:, 0], off[:, 1])
    slanted = mesh.points.copy()
    slanted[:, 0] += 0.6 * QUAD * off[:, 1] * numpy.exp(-((away / 9) ** 4))
    line = circle(2)

    before, after = (
        corners_near(each, line, rows=6)
        for each in (
            QuadMesh(slanted, mesh.quads),
            circled(with_circles(shape, line), QuadMesh(slanted, mesh.quads)),
        )
    )

    assert before.mean() > 15
    assert after.mean() < 0.6 * before.mean()


def test_circled_keeps_the_edges_of_the_shape():
    points, triangles = roof()
    mesh = rows(SIDE // int(QUAD))
    places = mesh.points - [SIDE / 2, 0, 0]
    places[:, 2] = -2 * numpy.maximum(numpy.abs(places[:, 0]) - 30, 0)
    edges = [straight((side, 0, 0), (side, SIDE, 0)) for side in (-30, 30)]
    shape = Shape(points, triangles, QUAD, edges)
    line = circle(2, x=30 - 4 * QUAD)

    after = circled(with_circles(shape, line), QuadMesh(places, mesh.quads))

    on_edge = numpy.abs(places[:, 0]) == 30
    assert ring_on(after, line)
    assert (
        numpy.linalg.norm(after.points[:, None] - places[on_edge], axis=2).min(axis=0).max() < 1e-6
    )


def test_circled_makes_both_sides_alike():
    shape, mesh = both_sides(*sheet(numpy.zeros_like))
    here, there = circle(2), circle(2, x=-MIDDLE)

    after = circled(with_circles(shape, here, there), mesh)

    left, right = after.points[after.points[:, 0] < 0], after.points[after.points[:, 0] > 0]
    order = [numpy.lexsort(numpy.round(side, 6).T) for side in (left * [-1, 1, 1], right)]
    assert (left * [-1, 1, 1])[order[0]] == pytest.approx(right[order[1]])
    assert ring_on(after, here)
    assert ring_on(after, there)


def test_circled_makes_both_where_the_quads_of_the_sides_differ():
    shape, mesh = lopsided(*sheet(numpy.zeros_like))
    here, there = circle(2), circle(2, x=-MIDDLE)

    after = circled(with_circles(shape, here, there), mesh)

    assert ring_on(after, here)
    assert ring_on(after, there)


def test_circled_leaves_the_other_side_alone_when_only_one_was_drawn():
    shape, mesh = both_sides(*sheet(numpy.zeros_like))

    after = circled(with_circles(shape, circle(2)), mesh)

    behind = [
        each.points[each.quads][(each.points[each.quads][:, :, 0] < -QUAD / 2).all(axis=1)]
        for each in (mesh, after)
    ]
    assert ring_on(after, circle(2))
    assert behind[1] == pytest.approx(behind[0])


def test_circled_leaves_out_a_circle_without_room_and_makes_the_others():
    shape, mesh = sheet(numpy.zeros_like)
    outside, inside = circle(2, x=0), circle(2)

    after = circled(with_circles(shape, outside, inside), mesh)

    assert ring_on(after, inside)
    assert len(open_edges(after)) == len(open_edges(mesh))


def test_small_circles_take_one_that_was_drawn_on_both_sides_once():
    here, again = circle(2), circle(2.1, x=MIDDLE + 0.2 * QUAD)

    circles, others = small_circles([here, again], surface_of(flat(SIDE, SIDE)), COUNT)

    assert len(circles) == 1
    assert circles[0] is here
    assert others == []


def test_circled_keeps_a_ring_where_it_is_when_it_makes_another_beside_it():
    shape, mesh = sheet(numpy.zeros_like)
    first, second = circle(2), circle(2, x=MIDDLE + 7 * QUAD)

    alone = circled(with_circles(shape, first), mesh)
    after = circled(with_circles(shape, first, second), mesh)

    ring = alone.points[ring_on(alone, first)]
    assert ring_on(after, second)
    assert numpy.linalg.norm(after.points[:, None] - ring, axis=2).min(axis=0).max() < 1e-9


def test_circled_lays_a_ring_over_the_mirror_alike_on_both_sides():
    # One side of the mirror is the image of the other, and the circle is not quite on a row.
    shape, mesh = sheet(numpy.zeros_like, aside=-MIDDLE)
    line = circle(1.2, x=0.0, y=MIDDLE + 1)

    made = circled(with_circles(replace(shape, mirror=0.0), line), mesh)

    across = made.points * [-1, 1, 1]
    away = numpy.linalg.norm(made.points[:, None] - across, axis=2).min(axis=1)
    assert ring_on(made, line)
    assert away.max() < 0.1 * QUAD
