import math

import pytest

from wf_reference.core.framing import PixelSize, View, place


def test_place_portrait_image_uses_target_height_as_display_size():
    placement = place(PixelSize(width=500, height=1000), target_height=2.0, view=View.FRONT)

    assert placement.display_size == 2.0


def test_place_landscape_image_scales_display_size_by_aspect():
    placement = place(PixelSize(width=2000, height=1000), target_height=2.0, view=View.FRONT)

    assert placement.display_size == 4.0


@pytest.mark.parametrize("view", [View.FRONT, View.SIDE])
def test_place_standing_view_lifts_image_to_rest_on_ground(view):
    placement = place(PixelSize(width=100, height=100), target_height=3.0, view=view)

    assert placement.location == (0.0, 0.0, 1.5)


def test_place_top_view_keeps_image_on_ground():
    placement = place(PixelSize(width=100, height=100), target_height=3.0, view=View.TOP)

    assert placement.location == (0.0, 0.0, 0.0)
    assert placement.rotation == (0.0, 0.0, 0.0)


def test_place_side_view_turns_image_toward_x_axis():
    placement = place(PixelSize(width=100, height=100), target_height=1.0, view=View.SIDE)

    assert placement.rotation == (math.pi / 2, 0.0, math.pi / 2)


@pytest.mark.parametrize("height", [0.0, -1.0])
def test_place_non_positive_height_raises(height):
    with pytest.raises(ValueError, match="Target height"):
        place(PixelSize(width=100, height=100), target_height=height, view=View.FRONT)


@pytest.mark.parametrize(("width", "height"), [(0, 10), (10, 0), (-1, 10)])
def test_pixel_size_non_positive_dimension_raises(width, height):
    with pytest.raises(ValueError, match="Image size"):
        PixelSize(width=width, height=height)
