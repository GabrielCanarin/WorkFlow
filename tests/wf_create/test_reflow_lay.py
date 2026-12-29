import numpy
import pytest
from quad_doubles import needs_engine
from reflow_wires import BALL, QUAD, WIRE, ball, round_tube, straight_tube

from wf_create.reflow.tubes.lay import LaidTube, faults_of, laid_tubes
from wf_create.reflow.tubes.wires import Tube
from wf_create.services.surface_topology import counted_edges

pytestmark = [pytest.mark.blender, needs_engine]


def laid(tube: Tube) -> list[LaidTube]:
    return laid_tubes(*ball(), [tube], QUAD)


def reach_of(tube: LaidTube) -> tuple[float, float]:
    along = tube.mesh.points[:, 0]
    return along.min(), along.max()


def test_laid_tubes_are_closed_rings_of_even_quads():
    (tube,) = laid(straight_tube(4, 30))

    assert (counted_edges(tube.mesh.quads)[1] == 2).all()
    assert faults_of(tube.mesh) == 0
    assert tube.columns == 8
    assert len(numpy.unique(tube.mesh.points[: tube.rings * 8, 0].round(6))) == tube.rings
    assert numpy.bincount(numpy.bincount(tube.mesh.quads.ravel()))[3] == 8


def test_laid_tubes_stop_a_little_under_the_skin_of_the_body():
    (tube,) = laid(straight_tube(0, 30))

    start, _ = reach_of(tube)
    assert BALL - 1.5 * WIRE < start < BALL


def test_laid_tubes_lead_an_end_on_into_the_body():
    (tube,) = laid(straight_tube(BALL + QUAD, 30))

    start, _ = reach_of(tube)
    assert BALL - WIRE < start < BALL


def test_laid_tubes_end_a_free_tip_round():
    (tube,) = laid(straight_tube(0, 30))

    _, end = reach_of(tube)
    last = tube.mesh.points[tube.rings * 8 - 8 : tube.rings * 8]
    assert 30 + 0.6 * WIRE < end < 30 + WIRE
    assert numpy.hypot(last[:, 1], last[:, 2]).max() < 0.7 * WIRE


def test_laid_tubes_inside_the_body_are_none():
    assert laid(straight_tube(-3, 3)) == []


def test_laid_tubes_round_a_bend_as_tight_as_the_tube_do_not_cross():
    turn = numpy.linspace(-numpy.pi / 2, numpy.pi / 2, 30)
    bend = numpy.stack((20 + numpy.cos(turn), 0 * turn, numpy.sin(turn)), axis=1)
    line = numpy.concatenate(([[0, 0, -1]], bend, [[0, 0, 1]]))

    (tube,) = laid(round_tube(line))

    assert faults_of(tube.mesh) == 0
    assert reach_of(tube)[1] > 20
