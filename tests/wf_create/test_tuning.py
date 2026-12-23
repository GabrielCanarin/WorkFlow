import pytest

from wf_create.core.tuning import (
    CREASE_STEPS,
    Tuning,
    crease_bar,
    crease_step,
    largest_hole,
    ring_room,
    smoothing_rounds,
)


def test_defaults_leave_the_flow_as_it_was():
    tuning = Tuning()

    assert crease_bar(tuning.creases) == 1
    assert ring_room(tuning.loops) == 1
    assert largest_hole(tuning.holes) == 8
    assert smoothing_rounds(tuning.smooth) == 0


def test_crease_bar_falls_as_the_slider_goes_up():
    bars = [crease_bar(step / CREASE_STEPS) for step in range(1, CREASE_STEPS + 1)]

    assert bars == sorted(bars, reverse=True)
    assert bars[0] > 2
    assert bars[-1] < 0.5


@pytest.mark.parametrize("meaning", [crease_bar, ring_room])
def test_nothing_is_looked_for_at_zero(meaning):
    assert meaning(0) is None


@pytest.mark.parametrize(("share", "step"), [(0, 0), (0.04, 0), (0.06, 1), (0.52, 5), (1, 10)])
def test_crease_step_is_the_nearest_one(share, step):
    assert crease_step(share) == step


def test_crease_bar_is_the_one_of_the_step_on_screen():
    assert crease_bar(0.52) == crease_bar(0.5)


def test_ring_room_shrinks_as_more_loops_are_asked_for():
    assert ring_room(0.1) > ring_room(0.5) > ring_room(1)


def test_largest_hole_goes_from_none_to_large_ones():
    assert largest_hole(0) == 0
    assert largest_hole(1) > 24


def test_smoothing_rounds_grow_with_the_slider():
    assert 0 < smoothing_rounds(0.5) < smoothing_rounds(1)


@pytest.mark.parametrize("share", [-0.1, 1.1])
def test_tuning_outside_the_slider_raises(share):
    with pytest.raises(ValueError, match="between 0 and 1"):
        Tuning(creases=share)
