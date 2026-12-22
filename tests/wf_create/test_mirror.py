import pytest

from wf_create.core.mirror import Plane, mirrors_itself, part_quads, sides_differ


@pytest.mark.parametrize(("axes", "part"), [("", 12_000), ("X", 6_000), ("XZ", 3_000)])
def test_part_quads_halves_for_every_plane(axes, part):
    planes = [Plane("XYZ".index(axis), 0.0) for axis in axes]

    assert part_quads(12_000, planes) == part


def test_part_quads_leaves_at_least_one():
    assert part_quads(1, [Plane(0, 0.0)] * 3) == 1


@pytest.mark.parametrize(
    ("share", "alone", "differ"), [(0.8, False, True), (0.93, True, True), (1.0, True, False)]
)
def test_share_says_when_an_axis_turns_on_and_when_the_sides_differ(share, alone, differ):
    assert mirrors_itself(share) is alone
    assert sides_differ(share) is differ
