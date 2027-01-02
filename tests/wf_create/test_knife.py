import pytest

from wf_create.core.knife import cut_off


def inside(outline: list[tuple[float, float]], place: tuple[float, float]) -> bool:
    within = False
    for (x, y), (to_x, to_y) in zip(outline, outline[1:] + outline[:1], strict=True):
        if (y > place[1]) != (to_y > place[1]):
            within ^= place[0] < x + (place[1] - y) / (to_y - y) * (to_x - x)
    return within


def test_cut_off_a_closed_stroke_is_what_it_goes_around():
    ring = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]

    assert cut_off(ring, closed=True) == ring


@pytest.mark.parametrize(
    ("stroke", "right", "left"),
    [
        ([(100.0, 500.0), (900.0, 500.0)], (500.0, 400.0), (500.0, 600.0)),
        ([(900.0, 500.0), (100.0, 500.0)], (500.0, 600.0), (500.0, 400.0)),
        ([(500.0, 100.0), (500.0, 900.0)], (600.0, 500.0), (400.0, 500.0)),
    ],
)
def test_cut_off_an_open_stroke_is_everything_to_its_right(stroke, right, left):
    outline = cut_off(stroke, closed=False)

    assert inside(outline, right)
    assert not inside(outline, left)


def test_cut_off_an_open_stroke_goes_on_past_its_ends():
    outline = cut_off(
        [(400.0, 500.0), (500.0, 560.0), (600.0, 500.0), (700.0, 500.0)], closed=False
    )

    assert inside(outline, (5_000.0, 499.0))
    assert not inside(outline, (5_000.0, 501.0))
    # To the left it goes on the way the stroke began, down and away from the middle.
    assert inside(outline, (300.0, 430.0))
    assert not inside(outline, (300.0, 450.0))


def test_cut_off_a_stroke_up_and_back_down_is_what_lies_between():
    outline = cut_off([(400.0, 0.0), (400.0, 500.0), (600.0, 500.0), (600.0, 0.0)], closed=False)

    assert inside(outline, (500.0, 200.0))
    assert inside(outline, (500.0, -3_000.0))
    assert not inside(outline, (300.0, 200.0))
    assert not inside(outline, (500.0, 600.0))
