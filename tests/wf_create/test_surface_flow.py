import math

import bmesh
import numpy
import pytest
from surface_shapes import block_with_hole, cube, cylinder, flat, ring
from thin_tube import rim_at, thin_tube

from wf_create.core.mirror import Plane
from wf_create.services import surface_chains
from wf_create.services.polylines import Line
from wf_create.services.surface_chains import lay_lines
from wf_create.services.surface_field import irregular_vertices, quad_directions
from wf_create.services.surface_flow import (
    Asked,
    carried_back,
    design_flow,
    row_edges,
)
from wf_create.services.surface_lines import crease_lines, surface_curvature, with_room_for
from wf_create.services.surface_mirror import Seam, cut, joined
from wf_create.services.surface_rings import closed_rings
from wf_create.services.surface_soften import softened
from wf_create.services.surface_topology import Surface, halves

pytestmark = pytest.mark.blender

NOTHING = numpy.zeros((0, 2), dtype=numpy.int64)


def circle(radius: float, height: float) -> Line:
    angle = numpy.linspace(0, math.tau, 121)
    x, y = radius * numpy.cos(angle), radius * numpy.sin(angle)
    return Line(numpy.stack((x, y, numpy.full_like(x, height)), axis=1), closed=True)


def creases(surface: Surface, quad: float) -> list[Line]:
    return crease_lines(surface, surface_curvature(surface), quad)


def waves(surface: Surface, length: float) -> numpy.ndarray:
    return numpy.full(len(surface.points), length)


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
    lines = creases(cube(40), 0.1)

    assert sum(line.length for line in lines) == pytest.approx(24, rel=0.25)
    for line in lines:
        on_faces = numpy.sort(numpy.abs(line.points), axis=1)[:, 1:]
        assert numpy.median(on_faces) > 0.9


def test_crease_lines_find_the_valley_of_a_fold():
    points, triangles = flat(40, 40)
    points[:, 2] = numpy.abs(points[:, 0] - 20)

    (valley,) = creases(Surface.of(points, triangles), 3.0)

    away_from_the_border = numpy.abs(valley.points[:, 1] - 20) < 14
    assert valley.points[away_from_the_border, 0] == pytest.approx(20, abs=0.1)
    assert valley.length > 30


def test_crease_lines_of_a_smooth_surface_are_none():
    assert creases(ring(), 0.05) == []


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


def test_design_flow_evens_out_the_sizes_it_is_given():
    box = cube(40)
    sizes = numpy.where(box.points[:, 2] > 0, 2.0, 0.5)

    flow = design_flow(box.points, box.triangles, 2_400, 600, sizes=sizes)

    first, second = box.edges.pairs.T
    jump = numpy.abs(numpy.log(flow.sizes[first] / flow.sizes[second]))
    assert flow.sizes[box.points[:, 2] > 0.95].max() == pytest.approx(2, rel=0.05)
    assert flow.sizes[box.points[:, 2] < -0.95].min() == pytest.approx(0.5, rel=0.05)
    assert jump.max() < 0.5


def test_design_flow_ignores_bumps_smaller_than_the_quads_that_stay():
    points, triangles = flat(60, 60)
    x, y = points[:, 0], points[:, 1]
    inside = numpy.sin(x * math.pi / 60) * numpy.sin(y * math.pi / 60)
    points[:, 2] = 0.6 * inside * numpy.sin(x * math.tau / 9) * numpy.sin(y * math.tau / 9)

    few, many = (design_flow(points, triangles, 900, stay) for stay in (30, 900))

    irregular = [
        len(irregular_vertices(Surface.of(flow.points, triangles), flow.directions))
        for flow in (few, many)
    ]
    assert irregular[0] == 0
    assert irregular[1] > 8


def test_design_flow_with_even_quads_asks_for_no_sizes():
    box = block_with_hole(6)

    assert not len(design_flow(box.points, box.triangles, 500, 500).sizes)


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


def test_closed_rings_keep_away_from_borders_and_creases():
    # The open ends are rings themselves, so the only place left is far from both of them.
    pipe = cylinder(height=6.0)
    around = numpy.cross((0.0, 0.0, 1.0), pipe.normals)
    around /= numpy.linalg.norm(around, axis=1)[:, None]
    low, high = pipe.points[:, 2].min(), pipe.points[:, 2].max()
    nothing = numpy.zeros(0, dtype=numpy.int64)

    (ring,) = closed_rings(pipe, around, nothing, [], 0.3)
    beside = [circle(1.0, ring.points[0, 2] + 0.1)]
    others = closed_rings(pipe, around, nothing, beside, 0.3)

    assert low + 2 < ring.points[:, 2].min()
    assert ring.points[:, 2].max() < high - 2
    assert all(abs(other.points[0, 2] - ring.points[0, 2]) > 0.6 for other in others)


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


def test_lay_lines_holds_the_other_lines_when_one_place_stays_spoiled(monkeypatch):
    pipe = cylinder()
    at_the_first = numpy.abs(pipe.middles()[:, 2] - 1) < 0.1
    looks = iter([True] * surface_chains._LOOSENINGS)
    monkeypatch.setattr(surface_chains, "_spoiled", lambda *_: at_the_first & next(looks, False))

    _, hard = lay_lines(pipe, [circle(1.0, 1.03), circle(1.0, 3.03)])

    assert set(numpy.round(pipe.points[numpy.unique(hard), 2], 1).tolist()) == {3.0}


def test_lay_lines_without_lines_changes_nothing():
    pipe = cylinder()

    laid, hard = lay_lines(pipe, [])

    assert laid.points == pytest.approx(pipe.points)
    assert hard.shape == (0, 2)


def test_design_flow_marks_both_sides_of_every_crease_of_a_cube():
    box = cube(40)

    flow = design_flow(box.points, box.triangles, 2_400, 2_400)

    kinds, faces, corners = flow.sharp.T
    starts = box.triangles[faces, corners]
    ends = box.triangles[faces, (corners + 1) % 3]
    sides = {(int(start), int(end)) for start, end in zip(starts, ends, strict=True)}
    assert len(sides) == len(flow.sharp) > 200
    assert all((end, start) in sides for start, end in sides)
    # The rings that cross the flat faces are neither convex nor concave.
    assert kinds.mean() > 0.5
    assert len(flow.directions) == len(box.triangles)


def test_design_flow_holds_a_rim_as_edges_right_where_the_walls_meet():
    points, quads = thin_tube(200, 60)

    flow = design_flow(points, halves(quads), 2_400, 600, lines=Asked(rims=[rim_at(1.96)]))

    _, faces, corners = flow.sharp.T
    held = halves(quads)[faces, corners]
    on_rim = points[held, 2] > 1.9
    turn = numpy.arctan2(*flow.points[held[on_rim], :2].T)
    top = flow.soft[:, 2].max()
    assert flow.points[held[on_rim], 2] == pytest.approx(top, abs=0.01)
    assert numpy.diff(numpy.sort(turn)).max() < 0.2


@pytest.mark.parametrize(("away", "held"), [(0.13, False), (0.4, True)])
def test_design_flow_holds_a_rim_along_the_cut_only_with_room_for_quads(away, held):
    # The quads that stay are 0.1 wide.
    points, triangles = flat(40, 80)
    points, planes = points / 40, [Plane(0, 0.0)]
    height = numpy.linspace(0, 2, 81)
    rim = Line(numpy.stack((numpy.full(81, away), height, numpy.zeros(81)), axis=1))

    flow = design_flow(points, triangles, 400, 200, planes, lines=Asked(rims=[rim]))

    assert bool(len(flow.rims)) == held


def test_design_flow_holds_a_drawn_line_as_edges():
    box = cube(40)
    turn = numpy.linspace(0, math.tau, 80)
    x, y = 0.5 * numpy.cos(turn), 0.5 * numpy.sin(turn)
    drawn = Line(numpy.stack((x, y, numpy.ones_like(x)), axis=1), closed=True)

    flow = design_flow(box.points, box.triangles, 2_400, 2_400, lines=Asked(drawn=[drawn]))

    middles = flow.points[box.triangles].mean(axis=1)
    out = numpy.hypot(middles[:, 0], middles[:, 1])
    beside = (numpy.abs(out - 0.5) < 0.03) & (middles[:, 2] > 0.9)
    along = numpy.stack((-middles[:, 1], middles[:, 0]), axis=1)[beside] / out[beside, None]
    share = numpy.abs((flow.directions[beside, :2] * along).sum(axis=1))
    # A quad runs both ways, so across the line is as good as along it.
    assert numpy.median(numpy.maximum(share, numpy.sqrt(1 - share**2))) > 0.98
    _, faces, corners = flow.sharp.T
    starts = flow.points[box.triangles[faces, corners]]
    on_line = numpy.abs(numpy.hypot(starts[:, 0], starts[:, 1]) - 0.5) < 0.03
    # Both sides of every edge around the ring.
    assert (on_line & (starts[:, 2] > 0.9)).sum() > 100


def test_design_flow_evens_out_the_shake_of_the_hand():
    points, triangles = flat(40, 40)
    x = numpy.linspace(5, 35, 200)
    shaken = Line(numpy.stack((x, 20 + 0.6 * numpy.sin(4 * x), 0 * x), axis=1))

    flow = design_flow(points, triangles, 400, 400, lines=Asked(drawn=[shaken]))

    # The ends stay where the user put them.
    inside = numpy.abs(flow.rows[:, 0] - 20) < 12
    assert numpy.abs(flow.rows[inside, 1] - 20).max() < 0.2


def test_design_flow_asks_for_smaller_quads_beside_a_drawn_line():
    points, triangles = flat(40, 40)
    line = Line(
        numpy.stack((numpy.full(30, 5.0), numpy.linspace(5, 35, 30), 0 * points[:30, 0]), 1)
    )

    flow = design_flow(points, triangles, 1_600, 400, lines=Asked(drawn=[line]))

    on_line, far = numpy.abs(points[:, 0] - 5) < 1, points[:, 0] > 30
    inside = numpy.abs(points[:, 1] - 20) < 10
    assert flow.near[on_line & inside].min() == 1
    assert flow.near[far].max() == 0
    assert (flow.sizes[on_line & inside] < 0.8 * flow.sizes[far].min()).all()


def test_design_flow_twice_gives_the_same_flow():
    box = block_with_hole(6)

    first, second = (design_flow(box.points, box.triangles, 500, 500) for _ in range(2))

    assert (first.sharp == second.sharp).all()
    assert (first.directions == second.directions).all()


def test_carried_back_returns_a_softened_surface_to_its_own_place():
    box = cube()
    soft = softened(box, waves(box, 0.6))
    corner = int(numpy.argmax(box.points.sum(axis=1)))
    assert numpy.linalg.norm(soft[corner] - box.points[corner]) > 0.04

    back = carried_back(soft, box.points, box, soft, 1_000)

    assert back == pytest.approx(box.points, abs=1e-5)


def test_softened_part_goes_on_past_the_seam():
    # A border stays where it is; the corners of the cube along the seam are eased like the rest.
    box = cube(20)
    planes = [Plane(0, 0.0)]
    part = Surface.of(*cut(box.points, box.triangles, planes))
    seam = Seam.of(part.points, part.triangles, planes)
    whole = Surface.of(*joined(part.points, part.triangles, seam))

    soft = softened(part, waves(part, 0.6), seam)

    assert soft == pytest.approx(softened(whole, waves(whole, 0.6))[: len(soft)], abs=1e-9)
    middle = soft[seam.on[:, 0]]
    assert middle[:, 0] == pytest.approx(0, abs=1e-9)
    assert numpy.abs(middle[:, 1:]).min(axis=1).max() < 0.99


def test_softened_thin_ring_keeps_its_size():
    turn, tilt = numpy.meshgrid(
        numpy.arange(24) * math.tau / 24, numpy.arange(12) * math.tau / 12, indexing="ij"
    )
    out = 1 + 0.2 * numpy.cos(tilt)
    points = numpy.stack((out * numpy.cos(turn), out * numpy.sin(turn), 0.2 * numpy.sin(tilt)), 2)
    vertex = numpy.arange(24 * 12).reshape(24, 12)
    beside, above = numpy.roll(vertex, -1, axis=0), numpy.roll(vertex, -1, axis=1)
    corner = numpy.roll(beside, -1, axis=1)
    triangles = numpy.concatenate(
        [
            numpy.stack(ends, axis=2).reshape(-1, 3)
            for ends in ((vertex, beside, corner), (vertex, corner, above))
        ]
    )

    tube = Surface.of(points.reshape(-1, 3), triangles)

    x, y, z = softened(tube, waves(tube, 0.3)).T

    assert numpy.hypot(numpy.hypot(x, y) - 1, z).mean() == pytest.approx(0.2, rel=0.05)


def test_design_flow_of_a_part_has_no_line_beside_the_seam():
    # The plane runs along the middle of a sharp ridge, which the seam already follows.
    points, triangles = flat(40, 40)
    points = points - (20, 20, 0)
    points[:, 2] = -numpy.abs(points[:, 0])
    planes = [Plane(0, 0.0)]
    part = cut(points, triangles, planes)

    flow = design_flow(*part, 200, 200, planes)

    seam = numpy.abs(part[0][:, 0]) < 1e-9
    _, faces, corners = flow.sharp.T
    ends = part[1][faces, corners], part[1][faces, (corners + 1) % 3]
    near = (part[0][ends[0], 0] < 5) & (part[0][ends[1], 0] < 5)
    along = numpy.abs(flow.points[ends[0]] - flow.points[ends[1]])[:, 0] < 0.5
    assert (seam[ends[0]] & seam[ends[1]])[near & along].all()
    assert (flow.points[seam, 0] == 0).all()


def test_row_edges_are_those_that_run_along_a_row_and_lie_on_it():
    # Unit quads, and a row along x a little beside the vertices at y = 1.
    x, y = numpy.meshgrid(numpy.arange(5.0), numpy.arange(4.0), indexing="ij")
    points = numpy.stack((x, y, numpy.zeros_like(x)), axis=2).reshape(-1, 3)
    corner = (numpy.arange(4)[:, None] * 4 + numpy.arange(3)).reshape(-1)
    quads = numpy.stack((corner, corner + 4, corner + 5, corner + 1), axis=1)
    row = numpy.stack((numpy.linspace(0, 4, 17), numpy.full(17, 1.2), numpy.zeros(17)), axis=1)
    ways = numpy.tile((1.0, 0, 0), (len(row), 1))

    held = row_edges(points, quads, row, ways)

    assert sorted(held.tolist()) == [[1, 5], [5, 9], [9, 13], [13, 17]]
    assert len(row_edges(points, quads, row[:0], ways[:0])) == 0


def test_with_room_for_keeps_the_most_important_of_lines_too_close():
    lines = [circle(1.0, height) for height in (0.0, 0.3, 2.0)]

    assert with_room_for(lines, 0.05) == lines
    assert with_room_for(lines, 0.3) == [lines[0], lines[2]]


def test_with_room_for_leaves_out_a_ring_too_small_for_the_quads():
    assert not with_room_for([circle(0.1, 0.0)], 0.3)


def test_design_flow_reads_the_creases_as_finely_as_asked():
    # Two folds closer than a large quad look like a crease between them.
    points, triangles = flat(60, 60)
    points[:, 2] = numpy.abs(numpy.abs(points[:, 0] - 30) - 3)

    large = design_flow(points, triangles, 100, 100)
    fine = design_flow(points, triangles, 100, 100, read_in=1_600)

    assert len(fine.sharp) < len(large.sharp)


def test_design_flow_lays_an_edge_between_the_parts_of_the_shape():
    tube, ring = cylinder(), circle(1.0, 2.03)

    flow = design_flow(tube.points, tube.triangles, 1_500, 1_500, lines=Asked(corners=[ring]))

    assert (numpy.abs(tube.points[:, 2] - 2.03) < 0.01).sum() == 0
    assert (numpy.abs(flow.points[:, 2] - 2.03) < 0.01).sum() >= 50
