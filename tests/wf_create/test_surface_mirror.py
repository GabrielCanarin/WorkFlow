import numpy
import pytest
from surface_shapes import cube, ring

from wf_create.core.mirror import Plane
from wf_create.services.surface_mirror import Seam, cut, joined, section
from wf_create.services.surface_topology import Surface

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


@pytest.mark.parametrize("place", [0.0, 0.013])
def test_section_is_the_closed_line_on_the_plane(place):
    whole = ring()

    line = section(whole.points, whole.triangles, Plane(2, place))

    assert numpy.abs(line[:, :, 2] - place).max() < 1e-12
    ends, uses = numpy.unique(line.reshape(-1, 3).round(9), axis=0, return_counts=True)
    assert len(ends)
    assert (uses % 2 == 0).all()


def test_section_away_from_the_mesh_is_empty():
    whole = ring()

    assert not len(section(whole.points, whole.triangles, Plane(2, 9.0)))
