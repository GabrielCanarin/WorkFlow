import math

import numpy
import pytest
from surface_shapes import flat

from wf_create.services.polylines import Line
from wf_create.services.surface_streams import held_rows
from wf_create.services.surface_topology import Surface

pytestmark = pytest.mark.blender

QUAD = 0.1


def rows(guides: list[Line], corners: list[bool]) -> list[Line]:
    # Every quad of the sheet runs along x.
    points, triangles = flat(40, 40)
    sheet = Surface.of(points / 20 - (1, 1, 0), triangles)
    directions = numpy.tile((1.0, 0, 0), (len(sheet.triangles), 1))
    return held_rows(sheet, directions, guides, corners, QUAD)


def wave(height: float = 0.0) -> Line:
    x = numpy.linspace(-0.6, 0.6, 60)
    return Line(numpy.stack((x, height + 0.05 * numpy.sin(8 * x), numpy.zeros_like(x)), axis=1))


def test_a_guide_becomes_a_row_that_follows_the_flow_from_its_middle():
    (row,) = rows([wave()], [False])

    assert numpy.ptp(row.points[:, 1]) < 1e-6
    assert abs(row.points[:, 1].mean()) < 0.02
    assert row.length == pytest.approx(wave().length, rel=0.15)


def test_a_corner_is_held_where_it_is():
    (row,) = rows([wave()], [True])

    assert numpy.ptp(row.points[:, 1]) == pytest.approx(0.1, abs=0.01)


def test_guides_close_to_a_held_row_only_guide():
    assert len(rows([wave(), wave(0.15)], [True, False])) == 1
    assert len(rows([wave(), wave(0.5)], [True, False])) == 2


def test_a_corner_beside_another_is_held_once():
    assert len(rows([wave(), wave(0.05)], [True, True])) == 1


def test_a_short_guide_holds_nothing():
    short = Line(numpy.array([(0.0, 0, 0), (0.2, 0, 0)]))

    assert rows([short], [False]) == []
    assert rows([], []) == []


def test_the_row_around_a_closed_guide_closes_too():
    turn = numpy.linspace(0, math.tau, 80)
    circle = Line(0.5 * numpy.stack((numpy.cos(turn), numpy.sin(turn), 0 * turn), axis=1), True)
    points, triangles = flat(40, 40)
    sheet = Surface.of(points / 20 - (1, 1, 0), triangles)
    out = sheet.middles()
    around = numpy.stack((-out[:, 1], out[:, 0], 0 * out[:, 0]), axis=1)
    around /= numpy.linalg.norm(around, axis=1)[:, None]

    (row,) = held_rows(sheet, around, [circle], [False], QUAD)

    assert row.closed
    assert numpy.hypot(*row.points[:, :2].T) == pytest.approx(0.5, abs=QUAD / 2)
