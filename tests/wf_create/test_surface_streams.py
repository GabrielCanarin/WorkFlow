import math

import numpy
import pytest
from surface_shapes import flat

from wf_create.services.polylines import Line
from wf_create.services.surface_streams import held_rows
from wf_create.services.surface_topology import Surface

pytestmark = pytest.mark.blender

QUAD = 0.1


def rows(guides: list[Line], lines: list[Line] = ()) -> list[Line]:
    # Every quad of the sheet runs along x.
    points, triangles = flat(40, 40)
    sheet = Surface.of(points / 20 - (1, 1, 0), triangles)
    directions = numpy.tile((1.0, 0, 0), (len(sheet.triangles), 1))
    return held_rows(sheet, directions, guides, lines, QUAD)


def wave(height: float = 0.0) -> Line:
    x = numpy.linspace(-0.6, 0.6, 60)
    return Line(numpy.stack((x, height + 0.05 * numpy.sin(8 * x), numpy.zeros_like(x)), axis=1))


def test_a_guide_becomes_a_row_that_follows_the_flow_from_its_middle():
    (row,) = rows([wave()])

    assert numpy.ptp(row.points[:, 1]) < 1e-6
    assert abs(row.points[:, 1].mean()) < 0.02
    assert row.length == pytest.approx(wave().length, rel=0.15)


def test_guides_close_to_a_line_or_to_another_only_guide():
    assert rows([wave()], [wave(0.15)]) == []
    assert len(rows([wave(), wave(0.15)])) == 1
    assert len(rows([wave(), wave(0.5)])) == 2


def test_a_short_guide_holds_nothing():
    short = Line(numpy.array([(0.0, 0, 0), (0.2, 0, 0)]))

    assert rows([short]) == []
    assert rows([]) == []


@pytest.mark.parametrize("aside", [0.0, 0.07])
def test_the_row_around_a_closed_guide_closes_too(aside):
    # Aside, the flow takes the row around in less than the length of the guide.
    turn = numpy.linspace(0, math.tau, 80)
    circle = 0.5 * numpy.stack((numpy.cos(turn), numpy.sin(turn), 0 * turn), axis=1)
    circle = Line(circle + numpy.array((aside, 0, 0)), True)
    points, triangles = flat(40, 40)
    sheet = Surface.of(points / 20 - (1, 1, 0), triangles)
    out = sheet.middles()
    around = numpy.stack((-out[:, 1], out[:, 0], 0 * out[:, 0]), axis=1)
    around /= numpy.linalg.norm(around, axis=1)[:, None]

    (row,) = held_rows(sheet, around, [circle], [], QUAD)

    assert row.closed
    assert numpy.hypot(*row.points[:, :2].T) == pytest.approx(0.5 - aside, abs=QUAD / 2)
    assert row.length == pytest.approx(math.tau * (0.5 - aside), rel=0.08)
