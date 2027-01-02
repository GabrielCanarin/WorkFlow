import numpy
import pytest
from surface_shapes import cube, ring

from wf_create.core.mirror import Plane
from wf_create.services.polylines import point_tree, reflected
from wf_create.services.surface_mirror import Seam, cut, joined, with_other_sides
from wf_create.services.surface_topology import Surface, counted_edges

pytestmark = pytest.mark.blender

# A strip of three quads from the plane x = 0 outwards.
STRIP = numpy.array([(x, y, 0) for x in range(4) for y in range(2)], dtype=float)
QUADS = numpy.array([(2 * x, 2 * x + 2, 2 * x + 3, 2 * x + 1) for x in range(3)])


def test_cut_keeps_one_side_and_ends_on_the_plane():
    whole = ring()

    points, triangles = cut(whole.points, whole.triangles, [Plane(0, 0.013)])

    part = Surface.of(points, triangles)
    border = points[numpy.unique(part.edges.border)]
    assert points[:, 0].min() == 0.013
    assert (border[:, 0] == 0.013).all()
    assert part.areas.min() > 0
    assert len(numpy.unique(triangles)) == len(points)


def test_cut_both_sides_together_have_the_whole_area():
    whole = ring()

    sides = [cut(whole.points, whole.triangles, [Plane(1, 0.2, side)]) for side in (1, -1)]

    area = sum(Surface.of(*side).areas.sum() for side in sides)
    assert area == pytest.approx(whole.areas.sum())


def test_cut_keeps_the_way_the_surface_faces():
    whole = cube()

    part = Surface.of(*cut(whole.points, whole.triangles, [Plane(0, 0.03), Plane(2, 0.01, -1)]))

    outward = (part.middles() - whole.points.mean(axis=0)) * part.normals
    assert (outward.sum(axis=1) > 0).all()


def test_cut_drops_a_wall_lying_in_the_plane():
    points = numpy.array([(0, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 0)], dtype=float)

    _, triangles = cut(points, numpy.array([(0, 1, 2), (0, 3, 1)]), [Plane(0, 0.0)])

    assert len(triangles) == 1


def test_cut_with_nothing_on_the_side_raises():
    whole = cube()

    with pytest.raises(ValueError, match="nothing on the side of X"):
        cut(whole.points, whole.triangles, [Plane(0, 50.0)])


def test_joined_closes_the_seam_and_faces_the_same_way():
    planes = [Plane(0, 0.0)]
    seam = Seam.of(STRIP, QUADS, planes)

    points, quads = joined(STRIP, QUADS, seam)

    assert len(points) == 2 * len(STRIP) - 2
    assert len(quads) == 6
    corners = points[quads]
    normals = numpy.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])
    assert (normals[:, 2] > 0).all()
    mirrored = points * (-1, 1, 1)
    assert {tuple(point) for point in mirrored + 0.0} == {tuple(point) for point in points + 0.0}


def test_joined_over_two_planes_makes_four_parts():
    planes = [Plane(0, 0.0), Plane(1, 0.0)]

    points, quads = joined(STRIP, QUADS, Seam.of(STRIP, QUADS, planes))

    assert len(quads) == 12
    assert len(points) == 7 * 3


def test_seam_holds_its_vertices_on_the_plane_and_the_rest_beside_it():
    moved = STRIP + numpy.array((0.05, 0, 0))
    seam = Seam.of(moved, QUADS, [Plane(0, 0.0)])
    moved[2, 0] = -0.4

    held = seam.hold(moved)

    assert (held[:2, 0] == 0).all()
    assert held[2, 0] >= 0
    assert (held[4:] == moved[4:]).all()
    assert (held[:, 1:] == moved[:, 1:]).all()


def test_seam_leaves_out_a_border_away_from_the_plane():
    seam = Seam.of(STRIP, QUADS, [Plane(0, 0.0)])

    assert seam.on[:, 0].tolist() == [True, True] + 6 * [False]


def test_joined_leaves_out_a_quad_that_lies_on_the_seam():
    # Its reflection would be the same quad again.
    points = numpy.array([(0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1), (1, 0, 0), (1, 0, 1)], float)
    quads = numpy.array([(0, 1, 2, 3), (0, 3, 5, 4)])

    _, whole = joined(points, quads, Seam([Plane(0, 0.0)], points[:, :1] == 0))

    assert len(whole) == 2


def test_seam_gives_a_short_edge_at_the_corner_to_one_plane_only():
    # The second vertex is next to nothing away from the first plane, along the other one.
    points = numpy.array([(0.0, 0, 0), (0.1, 0, 0), (0.6, 1, 0), (0, 1, 0), (1, 0, 0), (1, 1, 0)])
    quads = numpy.array([(0, 1, 2, 3), (1, 4, 5, 2)])

    seam = Seam.of(points, quads, [Plane(0, 0.0), Plane(1, 0.0)])

    assert seam.on.tolist() == [
        [True, True],
        [False, True],
        [False, False],
        [True, False],
        [False, True],
        [False, False],
    ]


def test_seam_reaching_more_vertices_holds_only_the_ones_it_had():
    seam = Seam((Plane(0, 0.0),), numpy.array([[True], [False]]))

    points = seam.reaching(4).hold(numpy.full((4, 3), 0.1))

    assert points[:, 0].tolist() == [0.0, 0.1, 0.1, 0.1]


@pytest.mark.parametrize("planes", [(Plane(0, 0.0),), (Plane(0, 0.0, -1), Plane(2, 0.0))])
def test_with_other_sides_makes_a_closed_shape_alike_across_every_plane(planes):
    box = cube(6)
    # One side has a dent the kept one has not.
    points = box.points.copy()
    points[(points[:, 0] * planes[0].side < -0.9) & (numpy.abs(points[:, 1]) < 0.5), 0] *= 0.5

    points, triangles = with_other_sides(points, box.triangles, planes)

    assert (counted_edges(triangles)[1] == 2).all()
    for plane in planes:
        away = point_tree(points).nearest(reflected(points, plane))[1]
        assert away.max() < 1e-9
    assert numpy.ptp(points, axis=0) == pytest.approx((2, 2, 2))
