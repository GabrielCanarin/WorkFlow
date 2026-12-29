import numpy
import pytest
from surface_shapes import cube, flat

from wf_create.services.surface_split import finer
from wf_create.services.surface_topology import counted_edges, face_normals


def longest_edge(points, triangles):
    ends = points[counted_edges(triangles)[0]]
    return numpy.linalg.norm(ends[:, 0] - ends[:, 1], axis=1).max()


def test_finer_keeps_a_mesh_with_no_long_edge_as_it_is():
    points, triangles = flat(4, 4)

    same = finer(points, triangles, longest=2)

    assert same[0] is points
    assert same[1] is triangles


def test_finer_is_the_same_closed_surface_without_a_long_edge():
    box = cube(1)

    points, triangles = finer(box.points, box.triangles, longest=0.3)

    assert longest_edge(points, triangles) <= 0.3
    assert (counted_edges(triangles)[1] == 2).all()
    normals, areas = face_normals(points, triangles)
    assert areas.sum() == pytest.approx(24)
    assert (numpy.einsum("ni,ni->n", normals, points[triangles].mean(axis=1)) > 0).all()


def test_finer_does_not_make_thousands_of_a_needle():
    points = numpy.array([[0, 0, 0], [1000, 0, 0], [1000, 0.2, 0]])

    points, triangles = finer(points, numpy.array([[0, 1, 2]]), longest=1)

    assert len(triangles) < 5000
    assert face_normals(points, triangles)[1].sum() == pytest.approx(100)
