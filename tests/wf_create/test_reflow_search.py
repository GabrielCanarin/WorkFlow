from types import SimpleNamespace

import numpy
import pytest
from quad_doubles import needs_engine
from reflow_wires import QUAD, RING, WIRE, ball, ball_with_ring, ring, rod, united

from wf_create.reflow.tubes import search
from wf_create.reflow.tubes.bare import corner_normals
from wf_create.reflow.tubes.search import TubeLine, tube_lines
from wf_create.services.solid import Mesh

pytestmark = [pytest.mark.blender, needs_engine]


def found_in(mesh: Mesh) -> list[TubeLine]:
    points, triangles = mesh
    return tube_lines(points, corner_normals(points, triangles), QUAD)


def test_tube_lines_follows_a_wire_from_body_to_body():
    (line,) = found_in(ball_with_ring())

    away = numpy.linalg.norm(line.points - [0, 0, RING - 2], axis=1)
    assert numpy.abs(away - RING).max() < 0.3 * WIRE
    assert abs(line.radius - WIRE) < 0.1 * WIRE
    assert 40 < line.length < 2 * numpy.pi * RING
    assert not line.closed
    assert line.tips == (None, None)


def test_tube_lines_goes_once_round_a_ring():
    (line,) = found_in(united(ring()))

    assert line.closed
    assert abs(line.length - 2 * numpy.pi * RING) < 3


def test_tube_lines_gives_the_round_tip_of_a_peg():
    (line,) = found_in(united(ball(), rod(0, 12)))

    (tip,) = [tip for tip in line.tips if tip is not None]
    assert numpy.linalg.norm(tip - [12, 0, 0]) < 0.2 * WIRE


def test_tube_lines_finds_none_in_a_ball():
    assert found_in(united(ball())) == []


def test_tube_lines_give_up_a_line_that_never_ends(monkeypatch):
    asked = []

    def walk(*given) -> bool:
        most, count = given[4], given[-1]
        asked.append(most)
        count._obj.value = most
        return False

    monkeypatch.setattr(search, "LIBRARY", SimpleNamespace(tubes_cloud_walk=walk))
    monkeypatch.setattr(search, "_once_round", lambda steps, _: (steps, False))
    lines = object.__new__(search._MiddleLines)
    lines._cloud, lines._free = None, lambda _: None

    steps, closed = lines._walked(numpy.zeros(3), numpy.ones(3), 1.0)

    assert not closed
    assert len(steps) == asked[-1] == max(asked)
    assert len(asked) < 5
