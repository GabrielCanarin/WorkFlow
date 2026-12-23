import math

import bmesh
import numpy
import pytest
from surface_shapes import block_with_hole, cube, cylinder, flat, ring

from wf_create.core.mirror import Plane
from wf_create.core.quads import quad_size
from wf_create.services import surface_chains
from wf_create.services.polylines import Line
from wf_create.services.surface_bends import crease_curvature, surface_curvature
from wf_create.services.surface_chains import lay_lines
from wf_create.services.surface_field import irregular_vertices, quad_directions
from wf_create.services.surface_flow import (
    Flow,
    carried_back,
    design_flow,
    part_creases,
    softened,
)
from wf_create.services.surface_lines import crease_lines, sparser
from wf_create.services.surface_mirror import Seam, cut
from wf_create.services.surface_rings import closed_rings
from wf_create.services.surface_topology import Surface

pytestmark = pytest.mark.blender

NOTHING = numpy.zeros((0, 2), dtype=numpy.int64)


def circle(radius: float, height: float) -> Line:
    angle = numpy.linspace(0, math.tau, 121)
    x, y = radius * numpy.cos(angle), radius * numpy.sin(angle)
    return Line(numpy.stack((x, y, numpy.full_like(x, height)), axis=1), closed=True)


def creases(surface: Surface, quad: float) -> list[Line]:
    return crease_lines(surface, crease_curvature(surface, quad), quad)


def designed(
    points: numpy.ndarray, triangles: numpy.ndarray, target: int, planes: list = (), **how: object
) -> Flow:
    surface = Surface.of(points, triangles)
    found = part_creases(surface, planes, quad_size(float(surface.areas.sum()), target))
    return design_flow(points, triangles, target, planes, creases=found, **how)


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


def test_crease_lines_of_two_close_corners_run_along_each_of_them():
    points, triangles = flat(60, 60)
    points[:, 2] = numpy.clip(points[:, 0] - 28, 0, 4)

    # Less than a quad and a half apart.
    lines = creases(Surface.of(points, triangles), 4.0)

    places = sorted(numpy.median(line.points[:, 0]) for line in lines)
    assert places == pytest.approx([28, 32], abs=0.4)


def test_crease_lines_give_each_other_more_room_where_there_are_many():
    # Pairs of close corners all over the sheet.
    points, triangles = flat(60, 60)
    x = points[:, 0]
    points[:, 2] = sum(numpy.clip(x - start, 0, 3) for start in (8, 28, 48))

    lines = creases(Surface.of(points, triangles), 4.0)

    places = sorted(float(numpy.median(line.points[:, 0])) for line in lines)
    gaps = numpy.diff(places)
    assert (gaps < 5).sum() <= 1
    assert all(any(abs(place - pair) < 5 for place in places) for pair in (10, 30, 50))


def test_sparser_keeps_the_most_important_of_two_close_lines():
    first, close, far = (
        Line(numpy.array([(x, 0.0, 0), (x, 5, 0), (x, 10, 0), (x, 15, 0)])) for x in (0.0, 1, 9)
    )

    kept = sparser([first, close, far], 1.0, 1.4)

    assert [line.points[0, 0] for line in kept] == [0, 9]


def test_crease_lines_leave_the_grain_of_a_surface():
    points, triangles = flat(60, 60)
    points[:, 2] = 0.3 * numpy.sin(points[:, 0] * math.tau / 6)

    assert creases(Surface.of(points, triangles), 3.0) == []


def test_crease_lines_do_not_join_a_dent_to_a_crease_it_does_not_reach():
    points, triangles = flat(80, 80)
    x, y = points[:, 0], points[:, 1]
    fold = numpy.abs(x - 60)
    # A furrow that points at the fold and ends 12 before it, four quads of flat ground.
    furrow = numpy.maximum(3 - numpy.abs(y - 40), 0) * (x < 48)
    points[:, 2] = numpy.where(x > 60, fold, 0) - furrow

    lines = creases(Surface.of(points, triangles), 3.0)

    assert any(numpy.abs(line.points[:, 0] - 60).max() < 1 for line in lines)
    assert not [
        line for line in lines if numpy.ptp(line.points[:, 0]) > 20 and line.points[:, 0].max() > 55
    ]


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


def test_quad_directions_end_rows_only_where_the_quads_grow():
    sheet = Surface.of(*flat(60, 60))
    bends, along = surface_curvature(sheet), sheet.points[:, 0] / 60
    even = numpy.ones(len(along))
    growing = numpy.exp(1.5 * numpy.clip(3 * along - 1, 0, 1) ** 2)

    without, plain, spread = (
        irregular_vertices(sheet, quad_directions(sheet, bends, [], NOTHING, 3.0, sizes=sizes))
        for sizes in (None, even, growing)
    )

    assert not len(without)
    assert not len(plain)
    assert len(spread)


def test_design_flow_asks_for_the_sizes_it_is_given_without_jumps():
    box = cube(40)
    sizes = numpy.where(box.points[:, 2] > 0, 2.0, 0.5)

    flow = designed(box.points, box.triangles, 2_400, sizes=sizes)

    first, second = box.edges.pairs.T
    jump = numpy.abs(numpy.log(flow.sizes[first] / flow.sizes[second]))
    # Less than asked for, which is what the engine makes without slanting the quads.
    assert flow.sizes[box.points[:, 2] > 0.95].max() == pytest.approx(2**0.6, rel=0.05)
    assert flow.sizes[box.points[:, 2] < -0.95].min() == pytest.approx(0.5**0.6, rel=0.05)
    assert jump.max() < 0.3


def test_design_flow_with_even_quads_asks_for_no_sizes():
    box = block_with_hole(6)

    assert not len(designed(box.points, box.triangles, 500).sizes)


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

    flow = designed(box.points, box.triangles, 2_400)

    kinds, faces, corners = flow.sharp.T
    starts = box.triangles[faces, corners]
    ends = box.triangles[faces, (corners + 1) % 3]
    sides = {(int(start), int(end)) for start, end in zip(starts, ends, strict=True)}
    assert len(sides) == len(flow.sharp) > 200
    assert all((end, start) in sides for start, end in sides)
    # The rings that cross the flat faces are neither convex nor concave.
    assert kinds.mean() > 0.5
    assert len(flow.directions) == len(box.triangles)


def test_design_flow_runs_along_a_drawn_line_without_an_edge_on_it():
    box = cube(40)
    turn = numpy.linspace(0, math.tau, 80)
    x, y = 0.5 * numpy.cos(turn), 0.5 * numpy.sin(turn)
    drawn = Line(numpy.stack((x, y, numpy.ones_like(x)), axis=1), closed=True)

    flow = designed(box.points, box.triangles, 2_400, drawn=[drawn])

    middles = flow.points[box.triangles].mean(axis=1)
    out = numpy.hypot(middles[:, 0], middles[:, 1])
    beside = (numpy.abs(out - 0.5) < 0.03) & (middles[:, 2] > 0.9)
    along = numpy.stack((-middles[:, 1], middles[:, 0]), axis=1)[beside] / out[beside, None]
    share = numpy.abs((flow.directions[beside, :2] * along).sum(axis=1))
    # A quad runs both ways, so across the line is as good as along it.
    assert numpy.median(numpy.maximum(share, numpy.sqrt(1 - share**2))) > 0.98
    _, faces, corners = flow.sharp.T
    starts = flow.points[box.triangles[faces, corners]]
    on_line = numpy.abs(numpy.hypot(starts[:, 0], starts[:, 1]) - 0.5) < 0.005
    assert (on_line & (starts[:, 2] > 0.9)).sum() < 40


def test_design_flow_twice_gives_the_same_flow():
    box = block_with_hole(6)

    first, second = (designed(box.points, box.triangles, 500) for _ in range(2))

    assert (first.sharp == second.sharp).all()
    assert (first.directions == second.directions).all()


def test_carried_back_returns_a_softened_surface_to_its_own_place():
    box = cube()
    soft = softened(box)
    corner = int(numpy.argmax(box.points.sum(axis=1)))
    assert numpy.linalg.norm(soft[corner] - box.points[corner]) > 0.05

    back = carried_back(soft, box.points, box, soft, 1_000)

    assert back == pytest.approx(box.points, abs=1e-5)


def test_softened_part_goes_on_past_the_seam():
    # A border stays where it is; the corners of the cube along the seam are eased like the rest.
    box = cube(20)
    planes = [Plane(0, 0.0)]
    part = Surface.of(*cut(box.points, box.triangles, planes))
    seam = Seam.of(part.points, part.triangles, planes)

    soft = softened(part, seam)

    middle = soft[seam.on[:, 0]]
    assert middle[:, 0] == pytest.approx(0, abs=1e-12)
    assert numpy.abs(middle[:, 1:]).min(axis=1).max() < 1 - 0.03


def test_design_flow_of_a_part_has_no_line_beside_the_seam():
    # The plane runs along the middle of a sharp ridge, which the seam already follows.
    points, triangles = flat(40, 40)
    points = points - (20, 20, 0)
    points[:, 2] = -numpy.abs(points[:, 0])
    planes = [Plane(0, 0.0)]
    part = cut(points, triangles, planes)

    flow = designed(*part, 200, planes)

    seam = numpy.abs(part[0][:, 0]) < 1e-9
    _, faces, corners = flow.sharp.T
    ends = part[1][faces, corners], part[1][faces, (corners + 1) % 3]
    near = (part[0][ends[0], 0] < 5) & (part[0][ends[1], 0] < 5)
    along = numpy.abs(flow.points[ends[0]] - flow.points[ends[1]])[:, 0] < 0.5
    assert (seam[ends[0]] & seam[ends[1]])[near & along].all()
    assert (flow.points[seam, 0] == 0).all()
