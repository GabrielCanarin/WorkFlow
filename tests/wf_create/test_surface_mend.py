import numpy
import pytest
from surface_shapes import block_with_hole, cube, welded

from wf_create.services.surface_mend import mended
from wf_create.services.surface_topology import counted_edges, triangle_tree

pytestmark = pytest.mark.blender

WALL, QUAD = 0.2, 0.6


def torn_wall():
    # A thin closed wall, 12 across, with a hole two units wide right through it.
    block = block_with_hole(2)
    return block.points * (1, 1, WALL), block.triangles


def height_at(mesh, place):
    hit = triangle_tree(*mesh).ray_cast((*place, 5.0), (0.0, 0.0, -1.0))[0]
    return None if hit is None else hit.z


def test_mended_closes_a_tear_level_with_the_wall_around_it(clean_scene):
    points, triangles = torn_wall()

    mesh = mended(points, triangles, QUAD, clean_scene)

    top = points[:, 2].max()
    assert height_at((points, triangles), (6.0, 6.0)) is None
    for place in ((6.0, 6.0), (5.4, 6.3), (6.5, 5.6)):
        assert height_at(mesh, place) == pytest.approx(top, abs=0.05 * QUAD)


def test_mended_keeps_the_wall_where_it_was(clean_scene):
    points, triangles = torn_wall()

    mesh = mended(points, triangles, QUAD, clean_scene)

    for place in ((2.0, 2.0), (3.5, 6.0), (9.0, 8.0)):
        assert height_at(mesh, place) == pytest.approx(points[:, 2].max(), abs=1e-4)


def test_mended_keeps_a_thin_wall_from_growing_past_its_end(clean_scene):
    points, triangles = torn_wall()

    made, _ = mended(points, triangles, QUAD, clean_scene)

    assert made[:, :2].min() > -0.05 * QUAD
    assert made[:, :2].max() < 12 + 0.05 * QUAD


def test_mended_leaves_no_open_edge_and_no_loose_bit(clean_scene):
    points, triangles = torn_wall()
    speck = cube()
    points = numpy.concatenate((points, 0.01 * speck.points + (6, 6, 0.1)))
    triangles = numpy.concatenate((triangles, speck.triangles + len(points) - len(speck.points)))
    dense = welded(points, triangles)

    _, made = mended(dense.points, dense.triangles, QUAD, clean_scene)

    assert (counted_edges(made)[1] == 2).all()
