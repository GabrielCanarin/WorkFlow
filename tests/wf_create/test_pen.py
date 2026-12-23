import pytest

from wf_create.core.pen import closes, pulled


def test_pulled_stays_while_the_string_is_loose():
    assert pulled((0, 0), (6, 8), 10) == (0, 0)


def test_pulled_follows_at_the_end_of_the_string():
    assert pulled((0, 0), (30, 40), 10) == pytest.approx((24, 32))


@pytest.mark.parametrize(
    ("pen", "travelled", "whole"),
    [((10, 0), 200, True), ((10, 0), 60, False), ((60, 0), 200, False)],
)
def test_closes_only_a_long_stroke_back_at_its_start(pen, travelled, whole):
    assert closes((0, 0), pen, travelled, 1.0) is whole


def test_closes_reaches_further_on_a_screen_with_large_buttons():
    assert not closes((0, 0), (40, 0), 400, 1.0)
    assert closes((0, 0), (40, 0), 400, 2.0)
