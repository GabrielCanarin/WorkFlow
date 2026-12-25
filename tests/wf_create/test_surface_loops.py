import math

import numpy
import pytest

from wf_create.core.mirror import Plane
from wf_create.services.polylines import Line
from wf_create.services.surface_loops import with_loops, with_mirrored_loops
from wf_create.services.surface_topology import counted_edges, outline_of, triangle_tree

pytestmark = pytest.mark.blender

SIDE = 16


def height(x: numpy.ndarray, y: numpy.ndarray, hill: float) -> numpy.ndarray:
    return hill * numpy.cos((x - SIDE / 2) / 6) * numpy.cos((y - SIDE / 2) / 6)


def sheet(hill: float = 0.0) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Unit quads facing up, on a hill this high.
    x, y = numpy.meshgrid(numpy.arange(SIDE + 1.0), numpy.arange(SIDE + 1.0), indexing="ij")
    points = numpy.stack((x, y, height(x, y, hill)), axis=2).reshape(-1, 3)
    corner = (numpy.arange(SIDE)[:, None] * (SIDE + 1) + numpy.arange(SIDE)).reshape(-1)
    beside = corner + SIDE + 1
    return points, numpy.stack((corner, beside, beside + 1, corner + 1), axis=1)


def sheet_triangles() -> tuple[numpy.ndarray, numpy.ndarray]:
    points, quads = sheet()
    return points, numpy.concatenate((quads[:, :3], quads[:, [0, 2, 3]]))


def oval(across: float, along: float, middle=(8.2, 7.9), way: int = 1, hill: float = 0.0) -> Line:
    turn = way * numpy.linspace(0, math.tau, 60)
    x, y = middle[0] + across * numpy.cos(turn), middle[1] + along * numpy.sin(turn)
    return Line(numpy.stack((x, y, height(x, y, hill)), axis=1), True)


def looped(line: Line, hill: float = 0.0):
    points, quads = sheet(hill)
    tree = triangle_tree(points, numpy.concatenate((quads[:, :3], quads[:, [0, 2, 3]])))
    return with_loops(points, quads, [line], tree), points, quads


def away(points: numpy.ndarray, across: float, along: float, middle=(8.2, 7.9)) -> numpy.ndarray:
    # 1 on the oval.
    return numpy.hypot((points[:, 0] - middle[0]) / across, (points[:, 1] - middle[1]) / along)


@pytest.mark.parametrize("way", [1, -1])
@pytest.mark.parametrize("hill", [0.0, 3.0])
@pytest.mark.parametrize(("across", "along"), [(1.2, 1.2), (1.6, 1.1), (2.5, 2.5)])
def test_a_circle_on_a_wall_becomes_a_ring_of_edges_and_another_inside(across, along, hill, way):
    (points, quads, missed), before, _ = looped(oval(across, along, way=way, hill=hill), hill)

    assert missed == []
    ring = numpy.flatnonzero(numpy.abs(away(points, across, along) - 1) < 0.03)
    ring = ring[ring >= len(before)]
    inner = quads[(away(points, across, along)[quads] < 1.03).all(axis=1)]
    assert len(ring) >= 6
    assert set(outline_of(inner.tolist())) == set(ring.tolist())
    # Every quad beside the ring, on both sides, has one whole edge of it.
    touching = numpy.isin(quads, ring).sum(axis=1)
    assert set(touching.tolist()) == {0, 2}
    assert (touching == 2).sum() == 2 * len(ring)


def test_a_loop_leaves_the_border_the_way_quads_face_and_the_edges_whole():
    (points, quads, _), before, old = looped(oval(1.3, 1.3))

    _, uses = counted_edges(quads)
    rim = numpy.unique(old[:, 0][before[old[:, 0], 0] == 0])
    corners = points[quads]
    normals = numpy.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])
    assert sorted(numpy.unique(uses).tolist()) == [1, 2]
    assert (uses == 1).sum() == 4 * SIDE
    assert (points[rim] == before[rim]).all()
    assert (normals[:, 2] > 0).all()


def test_a_loop_with_no_room_is_given_back_and_changes_nothing():
    line = oval(2, 2, middle=(0.5, 8))

    (points, quads, missed), before, old = looped(line)

    assert len(missed) == 1
    assert points is before
    assert quads is old


@pytest.mark.parametrize("place", [(15.6, 15.6), (15.0, 15.0)])
def test_a_loop_is_made_where_quads_elsewhere_were_folded_or_flat_already(place):
    points, quads = sheet()
    points[14 * (SIDE + 1) + 14, :2] = place
    tree = triangle_tree(*sheet_triangles())

    after, _, missed = with_loops(points, quads, [oval(1.3, 1.3)], tree)

    assert missed == []
    assert (numpy.abs(away(after[len(points) :], 1.3, 1.3) - 1) < 0.03).sum() >= 6


def test_two_loops_side_by_side_are_both_made():
    points, quads = sheet()
    tree = triangle_tree(points, numpy.concatenate((quads[:, :3], quads[:, [0, 2, 3]])))
    lines = [oval(1.3, 1.3, (4, 8)), oval(1.3, 1.3, (12, 8))]

    points, quads, missed = with_loops(points, quads, lines, tree)

    assert missed == []
    for middle in ((4, 8), (12, 8)):
        used = points[numpy.unique(quads)]
        assert (numpy.abs(away(used, 1.3, 1.3, middle) - 1) < 0.03).sum() >= 6


@pytest.mark.parametrize("middle", [(8, 8), (8, 7.7), (4.3, 7.8), (11.8, 8.2)])
def test_mirrored_loops_are_the_same_on_both_sides(middle):
    points, quads = sheet(2.0)
    tree = triangle_tree(points, numpy.concatenate((quads[:, :3], quads[:, [0, 2, 3]])))
    line = oval(1.6, 1.3, middle, hill=2.0)

    after, made = with_mirrored_loops(points, quads, [line], [Plane(0, 8.0)], tree)[:2]

    used = after[numpy.unique(made)]
    places = {tuple(place) for place in used.tolist()}
    assert len(made) > len(quads)
    assert {(16 - x, y, z) for x, y, z in places} == places
    assert (counted_edges(made)[1] == 1).sum() == 4 * SIDE


def test_mirrored_loops_with_no_room_on_one_side_change_nothing():
    points, quads = sheet()
    quads = quads[points[quads[:, 0], 0] < 12]
    tree = triangle_tree(points, numpy.concatenate((quads[:, :3], quads[:, [0, 2, 3]])))

    after, same = with_mirrored_loops(
        points, quads, [oval(1.3, 1.3, (4, 8))], [Plane(0, 8.0)], tree
    )

    assert after is points
    assert same is quads
