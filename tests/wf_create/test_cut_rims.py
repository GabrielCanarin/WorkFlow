import numpy
import pytest
from reflow_tubes import RADIUS, open_tube

from wf_create.reflow.cuts.rims import without_short_edges
from wf_create.services.surface_gaps import border_loops
from wf_create.services.surface_topology import face_normals, halves

pytestmark = pytest.mark.blender


def split_rim(short: float) -> tuple[numpy.ndarray, numpy.ndarray]:
    # A tube with a second vertex on each edge of its lower rim, so close to the first.
    tube = open_tube(rows=4)
    points, triangles = tube.points.copy(), halves(tube.quads)
    for at in numpy.flatnonzero(points[:, 2] == 0).tolist():
        (face,) = numpy.flatnonzero(
            (triangles == at).any(axis=1)
            & ((points[triangles][:, :, 2] == 0).sum(axis=1) == 2)
            & (triangles[:, [0, 1, 2]] == at).any(axis=1)
        )[:1]
        a, b, c = next(
            row
            for row in (numpy.roll(triangles[face], turn) for turn in range(3))
            if points[row[:2], 2].max() == 0
        )
        way = points[b] - points[a]
        points = numpy.vstack((points, points[a] + way * short / numpy.linalg.norm(way)))
        new = len(points) - 1
        triangles = numpy.vstack((numpy.delete(triangles, face, axis=0), (a, new, c), (new, b, c)))
    return points, triangles


def rims(points: numpy.ndarray, triangles: numpy.ndarray) -> list[numpy.ndarray]:
    return [points[loop] for loop in border_loops(triangles)]


def test_short_edges_of_a_rim_are_taken_out():
    points, triangles = without_short_edges(*split_rim(0.01), 0.05)

    lengths = [
        numpy.linalg.norm(rim - numpy.roll(rim, 1, axis=0), axis=1).min()
        for rim in rims(points, triangles)
    ]
    assert len(lengths) == 2
    assert min(lengths) > 0.05
    assert numpy.linalg.norm(points[:, :2], axis=1) == pytest.approx(RADIUS, abs=0.1)


def test_a_rim_without_short_edges_stays_as_it_is():
    given = split_rim(0.2)

    points, triangles = without_short_edges(*given, 0.05)

    assert (points == given[0]).all()
    assert (triangles == given[1]).all()


def test_a_short_edge_that_would_fold_a_triangle_stays():
    # One that leads round a corner of the rim: without it the triangle behind turns over.
    square = [(0, 0), (1, 0), (1, 1), (0, 1), (0.5, 0), (0.52, 0.3), (0.45, 0.2), (0.3, 0.5)]
    points = numpy.column_stack((square, numpy.zeros(8)))
    triangles = numpy.array(
        [(4, 5, 6), (6, 5, 7), (5, 2, 7), (5, 1, 2), (7, 2, 3), (0, 4, 6), (0, 6, 7), (0, 7, 3)]
    )

    kept, left = without_short_edges(points, triangles, 0.35)

    assert (face_normals(points, triangles)[0][:, 2] > 0).all()
    assert (face_normals(kept, left)[0][:, 2] > 0).all()
