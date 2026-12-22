import numpy
import pytest
from surface_shapes import ring

from wf_create.services.surface_repair import repaired
from wf_create.services.surface_topology import Surface

pytestmark = pytest.mark.blender


def test_repaired_drops_a_small_third_wall():
    whole = ring(24, 12)
    fin = numpy.append(whole.triangles[0, :2], len(whole.points))
    points = numpy.append(whole.points, whole.points[:1] * 1.2, axis=0)

    points, triangles = repaired(points, numpy.append(whole.triangles, [fin], axis=0), 2.0)

    assert len(triangles) == len(whole.triangles) - 2
    assert points[:, 0].max() == pytest.approx(1.4)


def test_repaired_keeps_large_walls_that_meet_at_one_edge():
    # Three walls around the same edge, all larger than any tear.
    points = numpy.array([(0, 0, 0), (0, 0, 9), (9, 0, 0), (-9, 5, 0), (-9, -5, 0)], float)
    triangles = numpy.array([(0, 1, 2), (0, 1, 3), (0, 1, 4)])

    points, kept = repaired(points, triangles, 2.0)

    assert len(kept) == 3
    assert Surface.of(points, kept).areas.min() > 30


def test_repaired_turns_every_triangle_to_the_same_side():
    whole = ring(24, 12)
    triangles = whole.triangles.copy()
    triangles[:200] = triangles[:200, ::-1]

    points, kept = repaired(whole.points, triangles, 1.0)

    turned = Surface.of(points, kept)
    outward = turned.middles() * (1, 1, 0)
    outward = turned.middles() - outward / numpy.linalg.norm(outward, axis=1)[:, None]
    assert len(kept) == len(triangles)
    assert ((turned.normals * outward).sum(axis=1) > 0).all()


def test_repaired_splits_two_sheets_that_touch_at_one_vertex():
    points = numpy.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0)], float)

    points, triangles = repaired(points, numpy.array([(0, 1, 2), (0, 3, 4)]), 0.1)

    assert len(points) == 6
    assert len(numpy.unique(triangles)) == 6
