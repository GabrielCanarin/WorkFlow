import numpy
import pytest
from surface_shapes import cube

from wf_create.services.surface_topology import blur_rounds, nearest_on, triangle_tree


@pytest.mark.parametrize("near", [0.01, 0.3, 5.0])
def test_nearest_on_finds_the_same_place_however_near_it_looks(near):
    box = cube(12)
    tree = triangle_tree(box.points, box.triangles)
    places = numpy.random.default_rng(0).uniform(-1.5, 1.5, (200, 3)).tolist()

    found = [nearest_on(tree, place, near) for place in places]

    assert found == [tree.find_nearest(place) for place in places]


def test_blur_rounds_grow_with_the_square_of_the_width_up_to_a_limit():
    assert blur_rounds(3, 1) == 18
    assert blur_rounds(3, 1e-6) == blur_rounds(3, 0) == 1000
