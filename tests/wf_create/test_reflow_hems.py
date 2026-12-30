import math

import numpy
import pytest
from surface_shapes import cube, cylinder, flat

from wf_create.reflow.quad_mesh import QuadMesh
from wf_create.reflow.rows.finish import eased, finished
from wf_create.reflow.rows.followed import Followed
from wf_create.reflow.rows.held import with_hems
from wf_create.reflow.rows.hems import Hems
from wf_create.reflow.shape import Shape


def test_hems_of_a_closed_shape_are_none():
    box = cube(4)

    assert not Hems.of(box.points, box.triangles, 0.5).lines


def test_hems_of_a_sheet_are_its_four_sides():
    points, triangles = flat(20, 10)

    hems = Hems.of(points, triangles, quad=2)

    assert sorted(line.length for line in hems.lines) == pytest.approx([10, 10, 20, 20])
    corners = sorted(map(tuple, hems.corners.round(6).tolist()))
    assert corners == [(0, 0, 0), (0, 10, 0), (20, 0, 0), (20, 10, 0)]
    for corner, (before, after) in zip(hems.corners, hems.joined, strict=True):
        assert hems.lines[before].points[-1] == pytest.approx(corner)
        assert hems.lines[after].points[0] == pytest.approx(corner)


def test_hems_of_a_pipe_are_two_whole_rings():
    pipe = cylinder()

    hems = Hems.of(pipe.points, pipe.triangles, quad=0.3)

    assert [line.closed for line in hems.lines] == [True, True]
    assert [line.length for line in hems.lines] == pytest.approx([math.tau] * 2, rel=0.01)
    assert not len(hems.corners)


@pytest.mark.parametrize("scale", [0.93, 1.1])
def test_eased_border_lies_on_the_border_of_the_shape(scale):
    # Ten quads a side, too small or too large for the sheet.
    points, triangles = flat(40, 40)
    laid, halves = flat(10, 10)
    quads = numpy.concatenate((halves[:100], halves[100:, 2:]), axis=1)
    mesh = QuadMesh((laid * 4 - (20, 20, 0)) * scale + (20, 20, 0), quads)

    made = eased(Shape(points, triangles, 4.0, []), mesh)

    border = (laid[:, :2] % 10 == 0).any(axis=1)
    off = numpy.minimum(made.points[:, :2], 40 - made.points[:, :2]).min(axis=1)
    assert off[border] == pytest.approx(0, abs=0.05)
    corner = (laid[:, :2] % 10 == 0).all(axis=1)
    assert (made.points[corner][:, :2] % 40 % 39.95).max() < 0.05


def squares(side: int) -> QuadMesh:
    points, halves = flat(side, side)
    return QuadMesh(points, numpy.concatenate((halves[: side**2], halves[side**2 :, 2:]), axis=1))


def corners_held(mesh: QuadMesh, hems: Hems, mates: numpy.ndarray) -> dict[tuple, int]:
    # The vertex that is held on two lines for each corner of the shape that has one.
    nothing = Followed([], {}, numpy.zeros((0, 2), dtype=int))
    held = with_hems(nothing, hems, mesh, 1.0, mates)
    pairs = zip(hems.joined.tolist(), hems.corners.tolist(), strict=True)
    corners = {tuple(both): tuple(at) for both, at in pairs}
    return {corners[tuple(on)]: vertex for vertex, on in held.on.items() if len(on) == 2}


def test_a_corner_too_far_from_its_vertex_takes_no_other():
    # The one of a single quad is out of reach. The next one would fold the quads of a small sheet.
    mesh, hems = squares(8), Hems.of(*flat(8, 8), quad=1.0)
    mesh.points[0] = (0.92, 0.92, 0)
    mesh.points[1] = (0, 0.95, 0)

    held = corners_held(mesh, hems, numpy.full(len(mesh.points), -1))

    assert (0, 0, 0) not in held
    assert len(held) == 3


def test_a_corner_between_two_alike_sides_is_held_by_neither_of_them():
    # A square stands on one corner, right between two vertices of the border.
    mesh, turn = squares(9), numpy.sqrt(0.5) * numpy.array(((1, 1, 0), (-1, 1, 0), (0, 0, 1)))
    points, triangles = flat(9, 9)
    hems = Hems.of(points @ turn, triangles, quad=1.0)
    lowest = tuple(hems.corners[hems.corners[:, 1].argmin()])
    mesh.points[:] = mesh.points @ turn
    left, right = 1, 10
    mesh.points[[0, left, right]] = [(0, 3, 0), (-0.4, 0.4, 0), (0.4, 0.4, 0)]
    mates = numpy.full(len(mesh.points), -1)

    alone = corners_held(mesh, hems, mates)
    mates[[left, right]] = right, left
    alike = corners_held(mesh, hems, mates)

    assert alone[lowest] in (left, right)
    assert lowest not in alike
    assert len(alike) == 3


def test_a_corner_is_held_by_the_vertex_of_a_single_quad_though_another_is_a_little_nearer():
    mesh, hems = squares(8), Hems.of(*flat(8, 8), quad=1.0)
    mesh.points[0] = (0.5, 0.5, 0)
    mesh.points[1] = (0, 0.5, 0)

    held = corners_held(mesh, hems, numpy.full(len(mesh.points), -1))

    assert held[0, 0, 0] == 0


def test_finished_part_does_not_go_to_the_border_of_the_shape():
    # Its own border runs near that of the shape.
    points, triangles = flat(40, 40)
    part = squares(8)
    part.points[:] = part.points * 4 + (3, 3, 0)

    made = finished(Shape(points, triangles, 4.0, []), part, part_of=4.0)

    assert made.points[:, :2].min() > 2
