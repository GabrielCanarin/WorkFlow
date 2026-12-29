import numpy
import pytest
from surface_shapes import cube

from wf_create.services.surface_layers import layers_of

pytestmark = pytest.mark.blender


def plates(count: int, thickness: float, gap: float) -> tuple[numpy.ndarray, numpy.ndarray]:
    plate = cube(12)
    points, triangles = [], []
    for number in range(count):
        height = number * (thickness + gap)
        points.append(plate.points * (1, 1, thickness / 2) + (0, 0, height))
        triangles.append(plate.triangles + number * len(plate.points))
    return numpy.concatenate(points), numpy.concatenate(triangles)


def test_layers_of_a_solid_block_are_none():
    box = cube(12)

    found = layers_of(box.points, box.triangles, 2_000, 12_000)

    assert found.closed is None
    assert found.needed is None


def test_layers_of_a_single_plate_have_no_gap_to_keep():
    found = layers_of(*plates(1, 0.02, 0), 2_000, 12_000)

    assert found.thin > 0.9
    assert found.crowded == pytest.approx(0, abs=0.01)
    assert found.closed is None


def test_layers_thinner_than_the_quads_say_how_many_would_do():
    found = layers_of(*plates(6, 0.02, 0.05), 2_000, 12_000)

    assert found.closed is None
    assert found.needed > 2_000


def test_layers_with_room_between_them_keep_half_of_it():
    # The thick block holds most of the surface that is not thin.
    block, thin = cube(12), plates(4, 0.03, 0.06)
    points = numpy.concatenate((block.points * 1.6 + (6, 0, 0), thin[0]))
    triangles = numpy.concatenate((block.triangles, thin[1] + len(block.points)))

    found = layers_of(points, triangles, 5_000, 12_000)

    assert 1 / 3 < found.thin < 0.5
    assert 0.25 <= found.closed <= 0.45
