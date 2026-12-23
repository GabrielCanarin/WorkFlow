import pytest

from wf_create.core.tuning import Tuning, largest_hole, smoothing_rounds


def test_defaults_leave_the_flow_as_it_was():
    tuning = Tuning()

    assert largest_hole(tuning.holes) == 8
    assert smoothing_rounds(tuning.smooth) == 0


def test_largest_hole_goes_from_none_to_large_ones():
    assert largest_hole(0) == 0
    assert largest_hole(1) > 24


def test_smoothing_rounds_grow_with_the_slider():
    assert 0 < smoothing_rounds(0.5) < smoothing_rounds(1)


@pytest.mark.parametrize("share", [-0.1, 1.1])
def test_tuning_outside_the_slider_raises(share):
    with pytest.raises(ValueError, match="between 0 and 1"):
        Tuning(holes=share)
