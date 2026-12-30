import numpy
import pytest
from bent_sheets import bent_sheet, crossed_walls

from wf_create.services.surface_apart import walls_apart
from wf_create.services.surface_fit import folded_vertices
from wf_create.services.surface_topology import halves, triangle_tree

pytestmark = pytest.mark.blender


def shown(points, quads, inner) -> int:
    # The vertices of the inner wall in front of the outer one, away from its rim.
    outer = triangle_tree(points, halves(quads[~inner[quads].any(axis=1)]))
    rim = (numpy.abs(points[:, 0]) > 6) | (points[:, 1] == 0) | (points[:, 1] == 8)
    places = points[inner & ~rim] + (0, 0, 1e-6)
    return sum(outer.ray_cast(place, (0, 0, 1))[0] is None for place in places.tolist())


def test_walls_apart_hides_the_back_wall_of_a_thin_plate():
    points, quads, inner = crossed_walls()

    made = walls_apart(points, quads, lambda moved: moved)

    assert shown(points, quads, inner) > 0
    assert shown(made, quads, inner) == 0
    assert numpy.abs(made - points).max() < 0.2
    assert not folded_vertices(made, quads).any()


def test_walls_apart_leaves_walls_that_have_room():
    points, quads, inner = crossed_walls()
    points[inner] *= (0.9, 1, 0.9)

    made = walls_apart(points, quads, lambda moved: moved)

    assert (made == points).all()


def test_walls_apart_leaves_a_corner():
    points, quads, _ = bent_sheet(12, 6.0)

    assert (walls_apart(points, quads, lambda moved: moved) == points).all()
