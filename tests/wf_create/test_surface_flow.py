import math

import bmesh
import numpy
import pytest
from surface_shapes import block_with_hole, cube, cylinder, flat, ring

from wf_create.services.polylines import Line
from wf_create.services.surface_chains import lay_lines
from wf_create.services.surface_field import irregular_vertices, quad_directions
from wf_create.services.surface_flow import carried_back, design_flow, softened
from wf_create.services.surface_lines import crease_lines, surface_curvature
from wf_create.services.surface_rings import closed_rings
from wf_create.services.surface_topology import Surface

pytestmark = pytest.mark.blender

NOTHING = numpy.zeros((0, 2), dtype=numpy.int64)


def circle(radius: float, height: float) -> Line:
    angle = numpy.linspace(0, math.tau, 121)
    x, y = radius * numpy.cos(angle), radius * numpy.sin(angle)
    return Line(numpy.stack((x, y, numpy.full_like(x, height)), axis=1), closed=True)


def quarter_turns(directions: numpy.ndarray, expected: numpy.ndarray) -> numpy.ndarray:
    # 1 when a direction is the expected one or square to it, -1 half way between both.
    return numpy.cos(4 * numpy.arccos(numpy.clip((directions * expected).sum(axis=1), -1, 1)))


def test_surface_curvature_of_a_cylinder_bends_only_around_it():
    pipe = cylinder()

    curvature = surface_curvature(pipe)

    inside = numpy.abs(pipe.points[:, 2] - 2) < 1
    assert curvature.bends[inside, 2] == pytest.approx(1.0, abs=0.05)
    assert curvature.bends[inside, 0] == pytest.approx(0.0, abs=0.05)
    assert numpy.abs(curvature.directions[inside, 2, 2]).max() < 0.05


def test_crease_lines_of_a_cube_run_along_its_edges():
    lines = crease_lines(cube(40), 0.1)

    assert sum(line.length for line in lines) == pytest.approx(24, rel=0.25)
    for line in lines:
        on_faces = numpy.sort(numpy.abs(line.points), axis=1)[:, 1:]
        assert numpy.median(on_faces) > 0.9


def test_crease_lines_find_the_valley_of_a_fold():
    points, triangles = flat(40, 40)
    points[:, 2] = numpy.abs(points[:, 0] - 20)

    (valley,) = crease_lines(Surface.of(points, triangles), 3.0)

    away_from_the_border = numpy.abs(valley.points[:, 1] - 20) < 14
    assert valley.points[away_from_the_border, 0] == pytest.approx(20, abs=0.1)
    assert valley.length > 30


def test_crease_lines_of_a_smooth_surface_are_none():
    assert crease_lines(ring(), 0.05) == []


def test_quad_directions_follow_the_hard_edges():
    points, triangles = flat(20, 20)
    turned = points.copy()
    turned[:, 0], turned[:, 1] = points[:, 0] + points[:, 1], points[:, 1] - points[:, 0]
    sheet = Surface.of(turned, triangles)

    directions = quad_directions(sheet, surface_curvature(sheet), [], NOTHING, 1.0)

    border = numpy.array([(math.sqrt(0.5), math.sqrt(0.5), 0.0)])
    assert quarter_turns(directions, border).min() > 0.99
    assert not len(irregular_vertices(sheet, directions))


def test_irregular_vertices_of_a_cube_are_its_eight_corners():
    # Eight is the fewest a closed surface without tunnels can have.
    box = cube()
    directions = quad_directions(box, surface_curvature(box), [], NOTHING, 0.1)

    irregular = irregular_vertices(box, directions)

    assert len(irregular) == 8
    assert numpy.abs(box.points[irregular]).min() > 0.7


def test_quad_directions_of_a_ball_without_a_main_bend_stay_calm():
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=6, radius=1)
    points = numpy.array([vertex.co[:] for vertex in bm.verts])
    triangles = numpy.array([[vertex.index for vertex in face.verts] for face in bm.faces])
    bm.free()
    ball = Surface.of(points, triangles)

    directions = quad_directions(ball, surface_curvature(ball), [], NOTHING, 0.08)

    # A ball needs at least 8.
    assert 8 <= len(irregular_vertices(ball, directions)) < 60


def test_closed_rings_go_around_a_cylinder_and_close():
    pipe = cylinder(height=6.0)
    # A slope of 3 %: every loop misses its own start.
    slanted = numpy.cross((0.0, 0.0, 1.0), pipe.normals) + numpy.array((0.0, 0.0, 0.03))
    slanted /= numpy.linalg.norm(slanted, axis=1)[:, None]

    rings = closed_rings(pipe, slanted, numpy.zeros(0, dtype=numpy.int64), [], 0.15)

    assert rings
    for line in rings:
        assert line.closed
        assert line.points[0] == pytest.approx(line.points[-1])
        assert line.length == pytest.approx(math.tau, rel=0.05)


def test_closed_rings_keep_away_from_a_crease_beside_them():
    pipe = cylinder(height=1.0, along=10)
    around = numpy.cross((0.0, 0.0, 1.0), pipe.normals)
    around /= numpy.linalg.norm(around, axis=1)[:, None]
    nothing = numpy.zeros(0, dtype=numpy.int64)
    assert closed_rings(pipe, around, nothing, [], 0.3)

    assert not closed_rings(pipe, around, nothing, [circle(1.0, 0.5)], 0.3)


def test_lay_lines_turns_a_ring_into_edges_without_folding():
    pipe = cylinder()

    laid, hard = lay_lines(pipe, [circle(1.0, 2.03)])

    vertices = numpy.unique(hard)
    assert len(hard) == len(vertices)
    assert laid.points[vertices, 2] == pytest.approx(2.03, abs=1e-6)
    assert ((laid.normals * pipe.normals).sum(axis=1) > 0.9).all()


def test_lay_lines_holds_nothing_where_there_is_no_room():
    # Two rings through the same row of triangles: only one can have the vertices.
    pipe = cylinder()

    laid, hard = lay_lines(pipe, [circle(1.0, 2.0), circle(1.0, 2.02)])

    assert len(hard)
    assert ((laid.normals * pipe.normals).sum(axis=1) > -0.25).all()


def test_lay_lines_without_lines_changes_nothing():
    pipe = cylinder()

    laid, hard = lay_lines(pipe, [])

    assert laid.points == pytest.approx(pipe.points)
    assert hard.shape == (0, 2)


def test_design_flow_marks_both_sides_of_every_crease_of_a_cube():
    box = cube(40)

    flow = design_flow(box.points, box.triangles, 2_400)

    kinds, faces, corners = flow.sharp.T
    starts = box.triangles[faces, corners]
    ends = box.triangles[faces, (corners + 1) % 3]
    sides = {(int(start), int(end)) for start, end in zip(starts, ends, strict=True)}
    assert len(sides) == len(flow.sharp) > 200
    assert all((end, start) in sides for start, end in sides)
    # The rings that cross the flat faces are neither convex nor concave.
    assert kinds.mean() > 0.5
    assert len(flow.directions) == len(box.triangles)


def test_design_flow_twice_gives_the_same_flow():
    box = block_with_hole(6)

    first, second = (design_flow(box.points, box.triangles, 500) for _ in range(2))

    assert (first.sharp == second.sharp).all()
    assert (first.directions == second.directions).all()


def test_carried_back_returns_a_softened_surface_to_its_own_place():
    box = cube()
    soft = softened(box)
    corner = int(numpy.argmax(box.points.sum(axis=1)))
    assert numpy.linalg.norm(soft[corner] - box.points[corner]) > 0.05

    back = carried_back(soft, soft, box.points, box.triangles, 1_000)

    assert back == pytest.approx(box.points, abs=1e-5)
