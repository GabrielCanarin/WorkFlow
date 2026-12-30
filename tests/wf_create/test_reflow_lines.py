import numpy
import pytest
from quad_doubles import needs_engine
from reflow_shapes import SIDE, raised, roof, straight, surface_of

from wf_create.core.mirror import Plane
from wf_create.reflow.guides.lines import few_lines
from wf_create.services.polylines import Line

pytestmark = [pytest.mark.blender, needs_engine]

EDGE = 30.0
MIDDLE = Plane(0, 0.0)
# So many quads that each is three wide.
COUNT = 2900


def edge(x: float, start: float = 10, end: float = SIDE - 10):
    return straight((x, start, 0), (x, end, 0))


def test_few_lines_follow_a_strong_corner_line():
    surface = surface_of(roof(EDGE), [edge(EDGE)])

    (line,) = few_lines(surface, COUNT, smooth=True)

    assert line.points[:, 0] == pytest.approx(EDGE, abs=0.5)
    assert line.length == pytest.approx(SIDE - 20, abs=3)
    assert not line.closed


def test_few_lines_leave_out_what_the_surface_does_not_turn_across():
    surface = surface_of(roof(EDGE), [edge(0.0)])

    assert few_lines(surface, COUNT, smooth=True) == []


def test_few_lines_without_corner_lines_are_none():
    assert few_lines(surface_of(roof()), COUNT, smooth=True) == []
    assert few_lines(surface_of(roof(), mirror=MIDDLE), COUNT, smooth=False) == []


def test_few_lines_give_both_sides_the_same_ones():
    surface = surface_of(roof(EDGE), [edge(EDGE)], MIDDLE)

    line, other = few_lines(surface, COUNT, smooth=True)

    assert line.points[:, 0].mean() == pytest.approx(EDGE, abs=0.5)
    assert numpy.array_equal(other.points, line.points[::-1] * [-1, 1, 1])


def test_few_lines_keep_away_from_what_one_side_has_alone():
    mesh = roof(EDGE)
    unlike = (numpy.abs(mesh[0][:, 1] - SIDE / 2) < 10) & (mesh[0][:, 0] > 0)
    surface = surface_of(mesh, [edge(EDGE)], MIDDLE, unlike)

    lines = few_lines(surface, COUNT, smooth=True)

    assert len(lines) == 4
    for line in lines:
        assert numpy.abs(line.points[:, 1] - SIDE / 2).min() > 10


def test_few_lines_give_none_to_a_shape_rich_in_lines_that_should_be_smooth():
    # The same two edges are far more for few large quads.
    surface = surface_of(roof(EDGE), [edge(EDGE), edge(-EDGE)], MIDDLE)

    assert few_lines(surface, 100, smooth=True) == []
    assert len(few_lines(surface, 100, smooth=False)) == 2


def test_few_lines_close_a_ring_round_a_boss():
    def table(away: numpy.ndarray) -> numpy.ndarray:
        return -3 * numpy.maximum(away - 5, 0)

    around = numpy.linspace(0, 2 * numpy.pi, 90)
    rim = numpy.stack((numpy.cos(around), numpy.sin(around), 0 * around), axis=1)
    rim = Line(15 * rim + [SIDE / 2, SIDE / 2, 0], True)

    (line,) = few_lines(surface_of(raised(table), [rim]), 10_000, smooth=True)

    away = numpy.linalg.norm(line.points[:, :2] - SIDE / 2, axis=1)
    assert line.closed
    assert numpy.array_equal(line.points[0], line.points[-1])
    assert away == pytest.approx(15, abs=1)
