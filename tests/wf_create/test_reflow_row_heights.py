import numpy
import pytest
from quad_doubles import needs_engine
from reflow_posts import QUAD, level_line, part_of, post

from wf_create.reflow.tubes.profiles import turned_bodies
from wf_create.reflow.tubes.row_heights import (
    LINE_TURNS,
    Extent,
    RoundLine,
    lines_round,
    read_round,
    rows_between,
)
from wf_create.services.polylines import Line

pytestmark = [pytest.mark.blender, needs_engine]


@pytest.fixture(scope="module")
def body():
    return turned_bodies(part_of(post(4)))[0]


def height_of(body, place: float) -> float:
    heights = body.points[:, 1] + body.axis.place[2]
    return float(numpy.interp(place, numpy.arange(len(body)), heights))


def level(place: float) -> RoundLine:
    return RoundLine(place, numpy.full(len(LINE_TURNS), place))


def test_lines_round_finds_a_level_line_at_its_height(body):
    (line,) = lines_round(body, [level_line(4)], QUAD)

    assert height_of(body, line.place) == pytest.approx(4, abs=0.2 * QUAD)
    assert numpy.ptp(line.places) < 1


def test_lines_round_puts_pieces_together(body):
    whole = level_line(4).points
    pieces = [Line(whole[:60]), Line(whole[70:])]

    (line,) = lines_round(body, pieces, QUAD)

    assert height_of(body, line.place) == pytest.approx(4, abs=0.2 * QUAD)


def test_lines_round_leaves_out_a_line_that_goes_half_round(body):
    assert lines_round(body, [Line(level_line(4).points[:60])], QUAD) == []


def test_lines_round_leaves_out_a_line_that_runs_along(body):
    up = numpy.linspace((1, 0, 2), (1, 0, 6), 100)

    assert lines_round(body, [Line(up)], QUAD) == []


def test_rows_between_are_even_without_lines():
    rows = rows_between(Extent(0, 80, None), [], 4, 4)

    assert rows.places == pytest.approx(numpy.arange(21) * 4)
    assert rows.lines == {}


def test_rows_between_puts_a_row_on_a_line_and_thin_ones_beside_it():
    line = level(33.0)

    rows = rows_between(Extent(0, 80, None), [line], 4, 4)

    ((number, there),) = rows.lines.items()
    high = numpy.diff(rows.places)
    assert there is line
    assert rows.places[number] == pytest.approx(33)
    assert max(high[number - 1], high[number]) < 0.8 * high.max()
    assert rows.places[-1] == pytest.approx(80)


def test_rows_between_leaves_out_a_line_at_an_end():
    rows = rows_between(Extent(0, 80, None), [level(3.0)], 4, 4)

    assert rows.lines == {}


def test_rows_between_goes_on_a_few_rows_inside_the_last_line_of_a_cap():
    # The wall, then the top from place 40 on.
    radii = numpy.interp(numpy.arange(81), [40, 80], [10, 0])

    rows = rows_between(Extent(0, 80, radii), [level(40.0)], 4, 4)

    (number,) = rows.lines
    assert len(rows.places) - 1 - number == 3
    assert rows.places[-1] < 80


def test_read_round_goes_on_over_half_a_turn():
    between = numpy.pi - (LINE_TURNS[1] - LINE_TURNS[0]) / 2
    values = numpy.zeros(len(LINE_TURNS))
    values[0] = 1

    read = read_round(numpy.array([between, between - 2 * numpy.pi]), LINE_TURNS, values)

    assert read == pytest.approx([0.5, 0.5])
