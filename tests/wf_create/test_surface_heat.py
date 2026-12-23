import bpy
import numpy
import pytest
from surface_shapes import cube, cylinder, flat

from wf_create.core.heat import example_sides
from wf_create.services.surface_heat import HeatMap, heat_map, on_places, quad_sizes

pytestmark = [pytest.mark.blender, pytest.mark.usefixtures("clean_scene")]

SIDE = 160
EAST = numpy.array([(1.0, 0.0, 0.0)] * 2)


def mapped(points: numpy.ndarray, triangles: numpy.ndarray):
    return heat_map(points, triangles, bpy.context.scene)


def sheet(height_of) -> tuple[numpy.ndarray, numpy.ndarray]:
    points, triangles = flat(SIDE, SIDE)
    points = points / SIDE - (0.5, 0.5, 0)
    points[:, 2] = height_of(points[:, 0])
    return points, triangles


def groove(x: numpy.ndarray, depth: float) -> numpy.ndarray:
    return -depth * numpy.exp(-((x / 0.012) ** 2))


def test_heat_map_of_a_cube_is_hot_on_the_edges_and_cold_on_the_faces():
    box = cube(40)

    heat = mapped(box.points / 2, box.triangles)

    second = numpy.sort(numpy.abs(heat.points), axis=1)[:, 1]
    assert numpy.median(heat.levels[second > 0.49, 0]) > 0.8
    assert numpy.median(heat.levels[second < 0.3, 0]) < 0.1


def test_heat_map_of_an_even_bend_asks_for_no_difference():
    pipe = cylinder()
    size = numpy.ptp(pipe.points, axis=0).max()

    heat = mapped(pipe.points / size, pipe.triangles)

    middle = numpy.abs(heat.points[:, 2] - numpy.median(heat.points[:, 2])) < 0.2
    assert numpy.ptp(heat.levels[middle, 0]) < 0.15


def test_heat_map_relief_drops_a_shallow_groove_and_keeps_a_deep_one_whole():
    both = sheet(lambda x: groove(x + 0.25, 0.003) + groove(x - 0.25, 0.03))

    heat = mapped(*both)

    shallow = numpy.abs(heat.points[:, 0] + 0.25) < 0.01
    deep = numpy.abs(heat.points[:, 0] - 0.25) < 0.01
    inside = numpy.abs(heat.points[:, 1]) < 0.4
    assert numpy.median(heat.levels[shallow & inside, 0]) > 0.6
    assert numpy.median(heat.levels[shallow & inside, -1]) < 0.2
    assert heat.levels[deep & inside, -1] == pytest.approx(heat.levels[deep & inside, 0], abs=0.02)


def test_heat_map_relief_keeps_the_middle_of_a_step():
    # There the surface crosses its softened self, so its own height is zero.
    step = sheet(lambda x: 0.02 * numpy.tanh(x / 0.01))

    heat = mapped(*step)

    middle = (numpy.abs(heat.points[:, 0]) < 0.02) & (numpy.abs(heat.points[:, 1]) < 0.4)
    assert heat.levels[middle, -1] == pytest.approx(heat.levels[middle, 0], abs=0.02)


def test_heat_map_cools_what_nobody_sees():
    outside, inside = cube(30), cube(30)
    points = numpy.concatenate((outside.points / 2, inside.points / 4))
    triangles = numpy.concatenate((outside.triangles, inside.triangles + len(outside.points)))

    heat = mapped(points, triangles)

    hidden = numpy.abs(heat.points).max(axis=1) < 0.3
    assert heat.levels[hidden].max() < 0.05
    assert heat.levels[~hidden, 0].max() > 0.8


def test_on_places_reads_the_map_anywhere_on_the_surface():
    box = cube(40)
    heat = mapped(box.points / 2, box.triangles)

    found = on_places(heat, numpy.array([(0.5, 0.0, 0.0), (0.5, 0.5, 0.0)]), EAST)

    assert found.shape == (2, heat.levels.shape[1])
    assert found[0, 0] < 0.1
    assert found[1, 0] > 0.8


def test_on_places_stays_on_the_side_of_a_thin_cloth_it_faces():
    outside, triangles = flat(1, 1)
    points = numpy.concatenate((outside, outside - (0, 0, 0.01)))
    levels = numpy.repeat([[1.0] * 5, [0.0] * 5], 4, axis=0)
    cloth = HeatMap(points, numpy.concatenate((triangles, triangles[:, ::-1] + 4)), levels)
    # Both closer to the inside, but the first one belongs to the outside.
    places = numpy.array([(0.5, 0.5, -0.008)] * 2)

    found = on_places(cloth, places, numpy.array([(0.0, 0.0, 1.0), (0.0, 0.0, -1.0)]))

    assert found[:, 0] == pytest.approx([1, 0])


@pytest.mark.parametrize("detail", [0.5, 1.0])
def test_quad_sizes_ask_for_more_difference_than_the_example_shows(detail):
    levels = numpy.array([(0.0,) * 5, (0.5,) * 5, (1.0,) * 5])

    large, mean, small = quad_sizes(levels, detail, 0.3)

    assert mean == pytest.approx(1)
    assert large * small == pytest.approx(1)
    assert large > example_sides(detail)[0]


def test_quad_sizes_without_detail_are_the_same():
    assert quad_sizes(numpy.array([(0.0,) * 5, (1.0,) * 5]), 0.0, 0.3) == pytest.approx([1, 1])


def test_quad_sizes_follow_the_paint_over_the_map():
    levels = numpy.zeros((3, 5))
    paint = numpy.array([(0, 0), (1, 1), (0.5, 0.5)])

    large, small, middle = quad_sizes(levels, 0.75, 0.3, paint)

    assert small < middle < large
    assert middle == pytest.approx(1)
