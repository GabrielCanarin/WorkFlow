import pytest

from wf_create.core.heat import RELIEF_HEIGHTS, example_sides, level_shares


def test_example_sides_without_detail_are_the_same():
    assert example_sides(0) == (1, 1)


@pytest.mark.parametrize(("detail", "times"), [(0.5, 1.5), (1, 2.25)])
def test_example_sides_grow_apart_with_the_detail(detail, times):
    largest, smallest = example_sides(detail)

    assert largest / smallest == pytest.approx(times)
    assert largest * smallest == pytest.approx(1)


@pytest.mark.parametrize(
    ("relief", "expected"),
    [
        (0, (1, 0, 0, 0, 0)),
        (0.5, (0, 0, 1, 0, 0)),
        (0.625, (0, 0, 0.5, 0.5, 0)),
        (1, (0, 0, 0, 0, 1)),
    ],
)
def test_level_shares_blend_the_two_nearest_levels(relief, expected):
    assert level_shares(relief) == pytest.approx(expected)
    assert len(expected) == len(RELIEF_HEIGHTS)
