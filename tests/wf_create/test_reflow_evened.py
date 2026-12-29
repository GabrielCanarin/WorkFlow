import numpy
import pytest
from quad_doubles import needs_engine
from surface_shapes import cube, flat

from wf_create.reflow.guides.evened import EvenedShapes, evened, vertex_normals
from wf_create.reflow.quad_mesh import edges_of

pytestmark = [pytest.mark.blender, needs_engine]


def beside(values, pairs):
    # The mean at the points each one shares an edge with, one point at a time.
    return numpy.array(
        [
            numpy.mean(
                [values[one if two == point else two] for one, two in pairs if point in (one, two)]
            )
            for point in range(len(values))
        ]
    )


def test_evened_takes_each_point_halfway_to_the_ones_beside_it():
    points, triangles = flat(3, 4)
    pairs, values = edges_of(triangles), numpy.sin(points[:, 0] * 7 + points[:, 1])

    once, twice = evened(values, pairs, 1), evened(values, pairs, 2)

    assert once == pytest.approx((values + beside(values, pairs)) / 2)
    assert twice == pytest.approx((once + beside(once, pairs)) / 2)


def test_evened_leaves_what_it_was_given_alone():
    points, triangles = flat(3, 3)
    before = points.copy()

    same = evened(points, edges_of(triangles), 0)
    evened(points, edges_of(triangles), 5)

    assert numpy.array_equal(same, before)
    assert numpy.array_equal(points, before)


def test_evened_keeps_a_point_without_edges():
    values = numpy.array([1.0, 3.0, 8.0])

    assert evened(values, numpy.array([[0, 1]]), 1).tolist() == [2, 2, 4]


def test_evened_shapes_are_the_same_with_and_without_the_sizes_between():
    box = cube(12)

    all_sizes = EvenedShapes(box.points, box.triangles, 0.3, (0.5, 1.0, 2.0))
    last = EvenedShapes(box.points, box.triangles, 0.3, (2.0,))

    assert numpy.array_equal(all_sizes.at(2.0), last.at(2.0))
    out = [numpy.linalg.norm(each, axis=1).max() for each in (all_sizes.at(2.0), box.points)]
    assert out[0] < out[1] - 0.3


def test_vertex_normals_face_out_of_a_cube():
    box = cube(8)
    inside_a_face = (numpy.abs(box.points) > 0.999).sum(axis=1) == 1

    normals = vertex_normals(box.points, box.triangles)[inside_a_face]

    assert normals == pytest.approx(numpy.trunc(box.points[inside_a_face] * 1.0000001))
