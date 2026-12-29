import numpy
import pytest
from quad_doubles import needs_engine
from reflow_shapes import SIDE, roof, straight, surface_of

from wf_create.reflow.guides.drawn import all_lines
from wf_create.services.polylines import Line

pytestmark = [pytest.mark.blender, needs_engine]

EDGE = 30.0
# So many quads that each is three wide.
COUNT = 2900


def edge(x: float) -> Line:
    return straight((x, 10, 0), (x, SIDE - 10, 0))


def test_all_lines_follow_the_corner_lines():
    drawn = all_lines(surface_of(roof(EDGE), [edge(EDGE), edge(-EDGE)]), COUNT, fine=True)

    assert sorted(round(line.points[:, 0].mean()) for line in drawn.lines) == [-30, 30]
    assert all(line.length == pytest.approx(SIDE - 20, abs=3) for line in drawn.lines)
    assert len(drawn.field) == len(drawn.shared_field) == 2


def test_all_lines_of_a_shape_without_corners_are_none():
    drawn = all_lines(surface_of(roof()), COUNT, fine=True)

    assert (drawn.lines, drawn.field, drawn.shared_field) == ([], [], [])


def test_all_lines_leave_out_what_the_surface_does_not_turn_across():
    assert all_lines(surface_of(roof(EDGE), [edge(0.0)]), COUNT, fine=True).lines == []


def test_all_lines_keep_one_of_two_that_run_beside_each_other():
    corners = [edge(EDGE), straight((EDGE + 1, 30, -2), (EDGE + 1, 90, -2))]

    (line,) = all_lines(surface_of(roof(EDGE), corners), COUNT, fine=True).lines

    assert line.length == pytest.approx(SIDE - 20, abs=3)


def test_all_lines_keep_the_shared_field_off_what_one_side_has_alone():
    mesh = roof(EDGE)
    unlike = numpy.abs(mesh[0][:, 1] - SIDE / 2) < 10

    drawn = all_lines(surface_of(mesh, [edge(EDGE)], unlike=unlike), COUNT, fine=True)

    assert len(drawn.lines) == len(drawn.field) == 1
    assert len(drawn.shared_field) == 2
    assert min(numpy.abs(line.points[:, 1] - SIDE / 2).min() for line in drawn.shared_field) > 10


def test_all_lines_lie_closer_with_few_quads():
    # Two edges between the room they need with even quads and with slightly smaller ones.
    gap = 1.66 * 3.6
    mesh = roof(gap / 2)
    corners = [edge(gap / 2), edge(-gap / 2)]
    count = round(quads_of(mesh, 3.6))

    few, many = (all_lines(surface_of(mesh, corners), count, fine=fine) for fine in (False, True))

    assert (len(few.lines), len(many.lines)) == (2, 1)


def quads_of(mesh: tuple[numpy.ndarray, numpy.ndarray], side: float) -> float:
    a, b, c = (mesh[0][mesh[1][:, corner]] for corner in range(3))
    return numpy.linalg.norm(numpy.cross(b - a, c - a), axis=1).sum() / 2 / side**2
