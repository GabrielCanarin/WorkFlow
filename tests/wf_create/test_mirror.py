import pytest

from wf_create.core.mirror import Plane, arrow, mirrors_itself, part_quads


@pytest.mark.parametrize(("axes", "part"), [("", 12_000), ("X", 6_000), ("XZ", 3_000)])
def test_part_quads_halves_for_every_plane(axes, part):
    planes = [Plane("XYZ".index(axis), 0.0) for axis in axes]

    assert part_quads(12_000, planes) == part


def test_part_quads_leaves_at_least_one():
    assert part_quads(1, [Plane(0, 0.0)] * 3) == 1


@pytest.mark.parametrize(("share", "alone"), [(0.8, False), (0.93, True), (1.0, True)])
def test_share_says_when_an_axis_turns_on(share, alone):
    assert mirrors_itself(share) is alone


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("side", [1, -1])
def test_arrow_goes_from_the_side_that_is_kept_to_the_other(axis, side):
    place = 0.5
    tail, tip, *wings = arrow(Plane(axis, place, side), (-1, -2, -3), (1, 2, 3))

    assert (tail[axis] - place) * side > 0
    assert tip[axis] - place == pytest.approx(place - tail[axis])
    assert all(tip[axis] * side < wing[axis] * side for wing in wings[1::2])
    assert all(wing == tip for wing in wings[::2])


@pytest.mark.parametrize(("axis", "beyond"), [(0, 2), (1, 2), (2, 0)])
def test_arrow_stands_clear_of_the_mesh(axis, beyond):
    high = (1, 2, 3)

    assert all(point[beyond] > high[beyond] for point in arrow(Plane(axis, 0), (-1, -2, -3), high))
