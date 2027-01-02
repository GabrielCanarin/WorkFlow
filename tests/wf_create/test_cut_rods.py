import numpy
import pytest
from reflow_tubes import RADIUS, capsule, open_tube, ring_at

from wf_create.reflow.cuts.rods import rod_in
from wf_create.reflow.quad_mesh import QuadMesh, edge_uses
from wf_create.services.polylines import Line
from wf_create.services.surface_fit import folded_vertices
from wf_create.services.surface_gaps import border_loops
from wf_create.services.surface_topology import corner_shape, halves

pytestmark = pytest.mark.blender

# The tube is 16 long around and 24 high, so this is how many quads of this size there are.
QUAD, AROUND, UP = 2.0, 8, 12


def tube() -> tuple[numpy.ndarray, numpy.ndarray]:
    mesh = open_tube()
    return mesh.points, halves(mesh.quads)


def ends(points: numpy.ndarray, triangles: numpy.ndarray) -> list[Line]:
    return [Line(points[[*loop, loop[0]]], True) for loop in border_loops(triangles)]


def rod(points: numpy.ndarray, triangles: numpy.ndarray) -> QuadMesh | None:
    return rod_in(points, triangles, ends(points, triangles), QUAD)


def squareness(mesh: QuadMesh) -> numpy.ndarray:
    return corner_shape(mesh.points[mesh.quads])[1].min(axis=1)


def outwards(mesh: QuadMesh, middles: numpy.ndarray) -> numpy.ndarray:
    # By quad, whether it faces away from the middle of the piece there.
    corners = mesh.points[mesh.quads]
    facing = numpy.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])
    return (facing * (corners.mean(axis=1) - middles)).sum(axis=1) > 0


def test_a_bar_between_two_cuts_is_rings_straight_across():
    mesh = rod(*tube())

    assert len(mesh.quads) == AROUND * UP
    assert squareness(mesh).min() > 0.95
    assert len(border_loops(mesh.quads)) == 2
    middles = mesh.points[mesh.quads].mean(axis=1) * (0, 0, 1)
    assert outwards(mesh, middles).all()


def test_a_bent_bar_keeps_its_rings_across_it():
    points, triangles = tube()
    # A quarter of a circle.
    turn, out = points[:, 2] * numpy.pi / 48, points[:, 0] + 48 / numpy.pi
    points = numpy.stack((out * numpy.cos(turn), points[:, 1], out * numpy.sin(turn)), axis=1)

    mesh = rod(points, triangles)

    assert len(mesh.quads) == AROUND * UP
    assert squareness(mesh).min() > 0.8
    assert not folded_vertices(mesh.points, mesh.quads).any()


def test_a_bar_cut_askew_fans_out_to_the_cut():
    points, triangles = tube()
    low = numpy.clip(1 - points[:, 2] / 12, 0, 1)
    points = points + numpy.outer(low / 2 * points[:, 0], (0, 0, 1))

    mesh = rod(points, triangles)

    assert len(mesh.quads) == AROUND * UP
    assert not folded_vertices(mesh.points, mesh.quads).any()
    assert squareness(mesh)[-AROUND * UP // 2 :].min() > 0.95


def test_a_bar_with_a_tip_is_closed_over_it():
    mesh = capsule()
    triangles = halves(mesh.quads)
    middles = mesh.points[triangles].mean(axis=1)

    made = rod(mesh.points, triangles[middles[:, 2] > 6])

    assert len(border_loops(made.quads)) == 1
    assert (edge_uses(made.quads)[1] <= 2).all()
    assert made.points[:, 2].max() > mesh.points[:, 2].max() - QUAD / 2
    assert squareness(made).min() > 0.3


@pytest.mark.parametrize("quad", [RADIUS / 2, 20.0])
def test_what_is_thick_or_no_longer_than_a_quad_is_no_bar(quad):
    points, triangles = tube()
    short = triangles if quad < RADIUS else triangles[:0]

    assert rod_in(points, short, ends(points, triangles)[: len(short)], quad) is None


def test_what_is_thick_between_thin_ends_is_no_bar():
    points, triangles = tube()
    bulge = 1 + numpy.sin(points[:, 2] * numpy.pi / 24)[:, None] * (1, 1, 0)

    assert rod(points * bulge, triangles) is None


def test_a_bar_with_an_opening_beside_the_cuts_is_no_bar():
    points, triangles = tube()

    assert rod_in(points, triangles, [Line(ring_at(0).points, True)], QUAD) is None
