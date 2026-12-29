import math

import numpy
import pytest
from surface_shapes import cube, cylinder, flat

from wf_create.reflow.quad_mesh import QuadMesh
from wf_create.reflow.rows.finish import eased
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
