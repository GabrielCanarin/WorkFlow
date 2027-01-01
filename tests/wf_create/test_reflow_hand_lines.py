import numpy
import pytest
from reflow_shapes import QUAD, SIDE, roof, straight, surface_of
from test_reflow_drawn import COUNT, EDGE, edge

from wf_create.reflow.guides.drawn import Drawn
from wf_create.reflow.guides.hand_lines import led_by_hand, near_shape

pytestmark = pytest.mark.blender


def found_at(*places: float) -> Drawn:
    lines = [edge(x) for x in places]
    return Drawn(lines, list(lines), list(lines))


def middles(lines) -> list[int]:
    return [round(line.points[:, 0].mean()) for line in lines]


def test_led_by_hand_without_a_line_is_what_was_found():
    found = found_at(EDGE)

    assert led_by_hand(found, [], surface_of(roof(EDGE)), COUNT) is found


def test_led_by_hand_puts_the_line_of_the_user_first():
    guides = led_by_hand(found_at(EDGE), [edge(-9.0)], surface_of(roof(EDGE)), COUNT)

    for lines in (guides.lines, guides.field, guides.shared_field):
        assert middles(lines) == [-9, 30]


def test_led_by_hand_takes_out_what_runs_beside_the_line_of_the_user():
    # A third of a quad away, and across it at one end.
    drawn = straight((-1.0, 10, 0), (2.0, SIDE - 10, 0))

    guides = led_by_hand(found_at(1.0, EDGE), [drawn], surface_of(roof(EDGE)), COUNT)

    assert len(guides.lines) == 2
    assert middles(guides.lines)[1] == 30


def test_led_by_hand_lays_the_line_on_the_surface():
    above = edge(-9.0)
    above.points[:, 2] = 1.0

    guides = led_by_hand(found_at(), [above], surface_of(roof(EDGE)), COUNT)

    assert guides.lines[0].points[:, 2] == pytest.approx(numpy.zeros(len(guides.lines[0].points)))


def test_led_by_hand_keeps_a_line_on_one_side_out_of_what_both_share():
    mesh = roof(EDGE)
    unlike = mesh[0][:, 0] < -5

    guides = led_by_hand(found_at(EDGE), [edge(-9.0)], surface_of(mesh, unlike=unlike), COUNT)

    assert middles(guides.field) == [-9, 30]
    assert middles(guides.shared_field) == [30]


def test_near_shape_leaves_out_what_runs_away_from_it():
    close, away = edge(-9.0), edge(-9.0)
    away.points[:, 2] = 5 * QUAD
    leaving = edge(9.0)
    leaving.points[:, 2] = numpy.maximum(leaving.points[:, 1] - SIDE / 2, 0)

    first, part = near_shape([close, away, leaving], surface_of(roof(EDGE)), COUNT)

    assert first is close
    assert part.points[:, 1].max() < SIDE / 2 + 2 * QUAD
