import pytest
from reflow_shapes import straight

from wf_create.reflow.guides.led_on import led_on

pytestmark = pytest.mark.blender

AWAY = straight((0, 50, 0), (40, 50, 0), 160)


def test_led_on_follows_the_weaker_line_on_both_sides():
    strong = straight((20, 0, 0), (30, 0, 0), 40)
    weaker = straight((0, 0.2, 0), (60, 0.2, 0), 240)

    line, other = led_on([strong, AWAY], [weaker], 1.0)

    assert line.points[0, 0] == pytest.approx(0, abs=0.3)
    assert line.points[-1, 0] == pytest.approx(60, abs=0.3)
    assert other is AWAY


def test_led_on_stops_before_another_line():
    strong = straight((20, 0, 0), (30, 0, 0), 40)
    weaker = straight((20, 0.2, 0), (60, 0.2, 0), 240)
    across = straight((45, -20, 0), (45, 20, 0), 160)

    line, _ = led_on([strong, across], [weaker], 1.0)

    assert line.points[-1, 0] == pytest.approx(44, abs=0.3)


def test_led_on_does_not_turn_off_with_a_weaker_line():
    strong = straight((20, 0, 0), (30, 0, 0), 40)
    weaker = straight((30, 0, 0), (30, 40, 0), 160)

    line, _ = led_on([strong, AWAY], [weaker], 1.0)

    assert line is strong


def test_led_on_leaves_a_line_alone_that_is_the_only_one():
    strong = straight((20, 0, 0), (30, 0, 0), 40)

    assert led_on([strong], [straight((0, 0, 0), (60, 0, 0), 240)], 1.0) == [strong]
