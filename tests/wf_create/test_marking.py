import pytest

from wf_create.core.marking import PART_COLORS, nearest_point, part_color, to_pixel


@pytest.mark.parametrize(
    ("view", "pixel"),
    [((0.0, 1.0), (0, 0)), ((1.0, 0.0), (199, 99)), ((0.5, 0.25), (100, 75))],
)
def test_to_pixel_maps_editor_coordinates_to_image_pixels_from_the_top_left(view, pixel):
    assert to_pixel(view, (200, 100)) == pixel


@pytest.mark.parametrize("view", [(-0.01, 0.5), (0.5, 1.01), (1.2, 0.2)])
def test_to_pixel_outside_the_image_is_none(view):
    assert to_pixel(view, (200, 100)) is None


def test_nearest_point_picks_the_closest_within_the_radius():
    points = {(0, 0): (0.0, 0.0), (0, 1): (10.0, 0.0), (1, 0): (13.0, 0.0)}

    assert nearest_point(points, (12.0, 1.0), 5.0) == (1, 0)
    assert nearest_point(points, (20.0, 0.0), 5.0) is None
    assert nearest_point({}, (0.0, 0.0), 5.0) is None


def test_part_color_cycles_through_distinct_colors():
    assert len(set(PART_COLORS)) == len(PART_COLORS)
    assert part_color(0) == PART_COLORS[0]
    assert part_color(len(PART_COLORS)) == PART_COLORS[0]
