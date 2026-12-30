from dataclasses import replace

import numpy
import pytest
from quad_doubles import needs_engine
from reflow_rings import MIDDLE, QUAD, sheet

from wf_create.reflow.rings.swell_scores import (
    Asked,
    beside_middle,
    irregular_price,
    marks_of,
    off_the_line,
)

ALONG = numpy.array([1.0, 0, 0])


def marks(points, mesh, shape, **asked):
    # Asked for by default: the quads of the sheet as they are.
    count = len(mesh.quads)
    default = Asked(mesh.quads, QUAD, ALONG, numpy.ones(count), numpy.zeros(count, dtype=bool))
    return marks_of(points, replace(default, **asked), shape.nearest, 0)


@pytest.mark.blender
@needs_engine
def test_marks_of_square_quads_mind_nothing():
    shape, mesh = sheet(numpy.zeros_like)

    found = marks(mesh.points, mesh, shape)

    assert found.score == pytest.approx(0)
    assert (found.worst, found.least, found.folded) == (pytest.approx(0), pytest.approx(1), 0)


@pytest.mark.blender
@needs_engine
@pytest.mark.parametrize("side", [QUAD / 2, QUAD * 2])
def test_marks_of_quads_that_are_not_of_the_size_asked_for_are_worse(side):
    shape, mesh = sheet(numpy.zeros_like)

    assert marks(mesh.points, mesh, shape, side=side).score > 1


@pytest.mark.blender
@needs_engine
def test_marks_mind_quads_that_do_not_run_as_the_rows_do():
    shape, mesh = sheet(numpy.zeros_like)

    found = marks(mesh.points, mesh, shape, way=numpy.array([1.0, 1.0, 0]))

    assert found.score == pytest.approx(45 * 0.12)


@pytest.mark.blender
@needs_engine
def test_marks_mind_less_how_the_quads_of_the_rings_run():
    shape, mesh = sheet(numpy.zeros_like)
    points = mesh.points.copy()
    points[:, 1] += 0.4 * numpy.minimum(points[:, 0] - MIDDLE, 0)
    turned = points[mesh.quads].mean(axis=1)[:, 0] < MIDDLE

    everywhere, but_the_rings = (
        marks(points, mesh, shape, ringed=ringed).score for ringed in (~turned & turned, turned)
    )

    assert but_the_rings < everywhere


@pytest.mark.blender
@needs_engine
def test_marks_count_quads_that_are_folded():
    shape, mesh = sheet(numpy.zeros_like)
    points = mesh.points.copy()
    inside = 20 * 41 + 20
    points[inside, 0] += 1.5 * QUAD

    found = marks(points, mesh, shape)

    assert found.folded == 2
    assert found.score > 40


@pytest.mark.blender
@needs_engine
def test_marks_of_a_quad_without_width_are_finite():
    shape, mesh = sheet(numpy.zeros_like)
    points = mesh.points.copy()
    points[mesh.quads[0]] = points[mesh.quads[0, 0]]

    found = marks(points, mesh, shape)

    assert numpy.isfinite(found.score)
    assert found.least == pytest.approx(0, abs=1e-6)


def test_irregular_price_is_higher_for_points_that_lie_close():
    apart, close = (numpy.array([(0, 0, 0), (away, 0, 0.0)]) for away in (2 * QUAD, QUAD / 2))
    around = numpy.array([3, 5])

    assert irregular_price(apart, around, QUAD) == pytest.approx(2)
    assert irregular_price(close, around, QUAD) == pytest.approx(3)


def test_irregular_price_is_higher_far_from_four_quads():
    assert irregular_price(numpy.zeros((1, 3)), numpy.array([6]), QUAD) == pytest.approx(4)


def test_irregular_price_of_no_points_is_nothing():
    assert irregular_price(numpy.empty((0, 3)), numpy.empty(0), QUAD) == 0


def test_beside_middle_counts_the_points_near_the_plane():
    places = numpy.array([(1, 0, 0), (1 + QUAD, 0, 0), (1 + 2 * QUAD, 0, 0.0)])

    assert beside_middle(places, 1.0, QUAD) == 2


def test_off_the_line_minds_only_where_the_line_holds():
    ring, line = numpy.array([(0, 1, 0), (5, 9, 0.0)]), numpy.array([(0, 0, 0), (5, 0, 0.0)])

    assert off_the_line(ring, line, numpy.array([1.0, 0])) == pytest.approx(1)
