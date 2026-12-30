import math

import numpy
import pytest
from quad_doubles import needs_engine
from reflow_sleeves import closed_row, neck
from reflow_tubes import COLUMNS, RADIUS, bottle, ring_at

from wf_create.reflow.limbs.lay import Laying
from wf_create.reflow.quad_mesh import edge_uses, edges_of
from wf_create.services.polylines import Line

pytestmark = [pytest.mark.blender, needs_engine]

HIGH, LOW = 20.0, 4.0


def laying() -> Laying:
    return Laying(closed_row(neck(), HIGH), closed_row(neck(), LOW), 1.0)


def test_laid_limb_is_a_tube_of_level_rows():
    limb = laying().laid(bottle(), [])

    assert limb.rows == [round(HIGH - LOW)]
    rows = limb.points.reshape(-1, COLUMNS, 3)
    assert numpy.ptp(rows[..., 2], axis=1) == pytest.approx(numpy.zeros(len(rows)), abs=0.05)
    away = numpy.linalg.norm(limb.points[:, :2], axis=1) / RADIUS
    assert math.cos(math.pi / COLUMNS) - 1e-6 <= away.min() <= away.max() <= 1 + 1e-6


def test_laid_limb_joins_the_quads_that_stay_the_same_way_round():
    mesh = bottle()

    limb = laying().laid(mesh, [])

    stays = numpy.delete(mesh.quads, limb.replaced, axis=0)
    quads = numpy.concatenate((stays, limb.quads))
    points = numpy.concatenate((mesh.points, limb.points))
    assert set(edge_uses(quads)[1].tolist()) == {2}
    corners = points[limb.quads]
    facing = numpy.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    outwards = corners.mean(axis=1) * [1, 1, 0]
    assert ((facing * outwards).sum(axis=1) > 0).all()
    assert len(edges_of(quads)) == 2 * len(quads)


def test_corner_row_lies_on_the_line_that_goes_round():
    lines = [ring_at(11.4)]

    corners = laying().corner_rows(lines)
    limb = laying().laid(bottle(), corners)

    assert len(corners) == limb.corner_rows == 1
    heights = limb.points[limb.corners - len(bottle().points)][:, 2]
    assert heights == pytest.approx(numpy.full(COLUMNS, 11.4), abs=0.1)


def slanted(height: float) -> Line:
    # Hardly at any one height does it go all round.
    turns = numpy.linspace(0, 2 * numpy.pi, 60)
    places = numpy.cos(turns), numpy.sin(turns), height / RADIUS + 0.5 / RADIUS * numpy.sin(turns)
    return Line(RADIUS * numpy.stack(places, axis=1), True)


def test_corner_rows_of_two_lines_that_are_as_good_are_both():
    corners = laying().corner_rows([slanted(8.0), slanted(15.0)])

    assert [corner.along for corner in corners] == pytest.approx([6.1, 14.1], abs=0.2)


def test_corner_rows_of_lines_along_the_limb_are_none():
    height = numpy.linspace(0, 24, 30)
    along = Line(numpy.stack((numpy.full(30, RADIUS), numpy.zeros(30), height), axis=1), False)

    assert laying().corner_rows([along]) == []


def test_laid_limb_takes_the_rows_of_the_one_across():
    limb = laying().laid(bottle(), [], rows=[9])

    assert limb.rows == [9]
    assert len(limb.quads) == 9 * COLUMNS


def test_laid_limb_with_other_corners_than_across_counts_its_own_rows():
    limb = laying().laid(bottle(), [], rows=[4, 5])

    assert limb.rows == [round(HIGH - LOW)]
