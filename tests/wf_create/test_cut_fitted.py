import math
from itertools import pairwise

import numpy
import pytest
from quad_sheets import quad_sheet
from reflow_shapes import straight
from reflow_tubes import COLUMNS, ROWS, moved, open_tube, ring_at

from wf_create.core.mirror import Plane
from wf_create.reflow.cuts.bands import Band, band_between
from wf_create.reflow.cuts.borders import Part, border_along
from wf_create.reflow.cuts.corners import with_corners
from wf_create.reflow.cuts.fitted import fitted
from wf_create.reflow.cuts.flat_corners import without_flat_corners, without_split_quads
from wf_create.reflow.cuts.halves import below_mirror, parted
from wf_create.reflow.cuts.patches import Patch, patch_in
from wf_create.reflow.quad_mesh import QuadMesh, edge_uses
from wf_create.services.polylines import Line, point_tree, reflected
from wf_create.services.sections import CutSeam
from wf_create.services.surface_fit import folded_vertices
from wf_create.services.surface_gaps import border_loops
from wf_create.services.surface_grid import Grid
from wf_create.services.surface_mirror import Seam, joined
from wf_create.services.surface_topology import halves, triangle_tree

pytestmark = pytest.mark.blender

MIDDLE = Plane(0, 0.0)


def turned(mesh: QuadMesh, angle: float) -> QuadMesh:
    cos, sin = math.cos(angle), math.sin(angle)
    return QuadMesh(mesh.points @ [[cos, sin, 0], [-sin, cos, 0], [0, 0, 1]], mesh.quads)


def walls(mesh: QuadMesh):
    return triangle_tree(mesh.points, halves(mesh.quads))


def places_on(mesh: QuadMesh, line: Line) -> numpy.ndarray:
    return mesh.points[border_along(mesh, line)]


def assert_meet(one: numpy.ndarray, other: numpy.ndarray) -> None:
    assert len(one) == len(other)
    assert point_tree(one).nearest(other)[1].max() == 0


def post_in_two(lower_columns: int) -> tuple[QuadMesh, QuadMesh]:
    # The lower one has other columns, which do not go on from those of the upper one.
    return open_tube(), moved(turned(open_tube(lower_columns), 0.13), (0, 0, -ROWS))


@pytest.mark.parametrize("columns", [COLUMNS, COLUMNS + 4, COLUMNS - 2])
def test_fitted_parts_have_the_same_vertices_on_the_cut(columns):
    upper, lower = post_in_two(columns)
    seam = CutSeam(ring_at(0), (0, 1))

    made = fitted([Part(upper, 1.0), Part(lower, 1.0)], [walls(upper), walls(lower)], [seam])

    ends = [places_on(mesh, seam.line) for mesh in made]
    assert_meet(*ends)
    assert ends[0][:, 2] == pytest.approx(0, abs=1e-9)
    steps = numpy.linalg.norm(ends[0] - numpy.roll(ends[0], 1, axis=0), axis=1)
    assert steps.max() < 1.4 * steps.min()
    for mesh in made:
        assert not folded_vertices(mesh.points, mesh.quads).any()


def test_fitted_leaves_what_is_far_from_the_cut():
    upper, lower = post_in_two(COLUMNS)

    made, _ = fitted(
        [Part(upper, 1.0), Part(lower, 1.0)],
        [walls(upper), walls(lower)],
        [CutSeam(ring_at(0), (0, 1))],
    )

    far = upper.points[:, 2] > 10
    assert made.points[far] == pytest.approx(upper.points[far])


def test_fitted_parts_over_the_mirror_stay_alike():
    upper, lower = open_tube(), moved(open_tube(COLUMNS + 4), (0, 0, -ROWS))
    seam = CutSeam(ring_at(0), (0, 1))
    parts = [Part(upper, 1.0, MIDDLE), Part(lower, 1.0, MIDDLE)]
    # The triangles of a tube of few quads are not alike on both sides.
    fine = open_tube(4 * COLUMNS)

    made = fitted(parts, [walls(fine), walls(moved(fine, (0, 0, -ROWS)))], [seam])

    assert_meet(*(places_on(mesh, seam.line) for mesh in made))
    for mesh in made:
        used = mesh.points[numpy.unique(mesh.quads)]
        assert point_tree(used).nearest(reflected(used, MIDDLE))[1].max() < 0.05


def test_fitted_band_goes_from_one_part_to_the_other():
    upper, lower = open_tube(), moved(turned(open_tube(COLUMNS + 2), 0.1), (0, 0, -ROWS - 2))
    between = moved(open_tube(rows=2), (0, 0, -2))
    lines = [ring_at(0), ring_at(-2)]
    band = band_between(between.points, halves(between.quads), lines, 1.0, None)
    seams = [CutSeam(lines[0], (0, 1)), CutSeam(lines[1], (1, 2))]

    made = fitted(
        [Part(upper, 1.0), band, Part(lower, 1.0)],
        [walls(upper), walls(between), walls(lower)],
        seams,
    )

    assert isinstance(band, Band)
    for at, line in enumerate(lines):
        assert_meet(places_on(made[at], line), places_on(made[at + 1], line))
    assert len(made[1].quads) % 2 == 0


def test_fitted_lid_on_a_band_takes_the_number_of_the_part_below_it():
    # A box with a flat lid, cut off around the lid and a little below it.
    lower, between = open_tube(COLUMNS - 6), moved(open_tube(rows=2), (0, 0, ROWS))
    lines = [ring_at(ROWS + 2), ring_at(ROWS)]
    band = band_between(between.points, halves(between.quads), lines, 1.0, None)
    rim = lines[0].points
    around = numpy.arange(len(rim))
    disk = numpy.stack((around, numpy.roll(around, -1), numpy.full(len(rim), len(rim))), axis=1)
    points = numpy.vstack((rim, rim.mean(axis=0)))
    lid = patch_in(points, disk, lines[:1], 1.0, None)

    made = fitted(
        [lid, band, Part(lower, 1.0)],
        [triangle_tree(points, disk), walls(between), walls(lower)],
        [CutSeam(lines[0], (0, 1)), CutSeam(lines[1], (1, 2))],
    )

    assert isinstance(lid, Patch)
    for at, line in enumerate(lines):
        assert_meet(places_on(made[at], line), places_on(made[at + 1], line))


def test_fitted_band_between_parts_that_do_not_agree_is_not_filled(monkeypatch):
    for name in ("beside", "with_count"):
        monkeypatch.setattr(f"wf_create.reflow.cuts.fitted.{name}", lambda part, *_: part)
    upper, lower = open_tube(), moved(open_tube(COLUMNS + 2), (0, 0, -ROWS - 2))
    between, lines = moved(open_tube(rows=2), (0, 0, -2)), [ring_at(0), ring_at(-2)]
    band = band_between(between.points, halves(between.quads), lines, 1.0, None)

    made = fitted(
        [Part(upper, 1.0), band, Part(lower, 1.0)],
        [walls(upper), walls(between), walls(lower)],
        [CutSeam(lines[0], (0, 1)), CutSeam(lines[1], (1, 2))],
    )

    assert made[1] is None


def test_fitted_patch_takes_the_vertices_of_the_part_around_it():
    # A sheet with a square window, and what was cut out of it.
    sheet = QuadMesh(*quad_sheet(12, 12))
    middles = sheet.points[sheet.quads].mean(axis=1)
    inside = ((middles[:, :2] > 4) & (middles[:, :2] < 8)).all(axis=1)
    frame, pane = (QuadMesh(sheet.points, sheet.quads[own]) for own in (~inside, inside))
    corners = [(4, 4, 0), (8, 4, 0), (8, 8, 0), (4, 8, 0), (4, 4, 0)]
    sides = [straight(*ends).points for ends in pairwise(corners)]
    line = Line(numpy.concatenate(sides), True)
    patch = patch_in(pane.points, halves(pane.quads), [line], 1.0, None)

    made = fitted([Part(frame, 1.0), patch], [walls(frame), walls(pane)], [CutSeam(line, (0, 1))])

    assert isinstance(patch, Patch)
    assert len(made[1].quads) == 16
    assert_meet(places_on(made[0], line), places_on(made[1], line))


def test_corners_leave_no_two_vertices_in_one_place():
    # Cuts from edge to edge that end one vertex after another: every second one may be a corner.
    sheet = QuadMesh(*quad_sheet(6, 6))
    lines = [straight((0, 0, 0), (3, 0, 0)), straight((3, 0, 0), (6, 0, 0))]

    found = with_corners(Part(sheet, 1.0), lines).mesh

    (loop,) = border_loops(found.quads)
    border = found.points[loop]
    steps = numpy.linalg.norm(border - numpy.roll(border, 1, axis=0), axis=1)
    assert steps.min() > 0.3
    assert [len(border_along(found, line)) % 2 for line in lines] == [1, 1]


def test_fitted_patch_with_too_few_vertices_around_it_is_not_filled():
    # One quad of the sheet is the window, and a grid takes more than four vertices.
    sheet = QuadMesh(*quad_sheet(3, 3))
    frame = QuadMesh(sheet.points * 4, numpy.delete(sheet.quads, 4, axis=0))
    pane = QuadMesh(*quad_sheet(4, 4))
    pane = QuadMesh(numpy.add(pane.points, (4, 4, 0)), pane.quads)
    corners = [(4, 4, 0), (8, 4, 0), (8, 8, 0), (4, 8, 0), (4, 4, 0)]
    line = Line(numpy.concatenate([straight(*ends).points for ends in pairwise(corners)]), True)
    patch = patch_in(pane.points, halves(pane.quads), [line], 1.0, None)

    made = fitted([Part(frame, 4.0), patch], [walls(frame), walls(pane)], [CutSeam(line, (0, 1))])

    assert isinstance(patch, Patch)
    assert len(made[0].quads) == 8
    assert made[1] is None


def test_fitted_part_on_both_sides_of_a_cut_meets_itself():
    # A tube bent round until its ends meet.
    rows = 2 * ROWS
    tube, far = open_tube(rows=rows), rows / math.tau
    angle = tube.points[:, 2] / far
    away = far + tube.points[:, 0]
    bent = numpy.stack(
        (away * numpy.cos(angle), tube.points[:, 1], away * numpy.sin(angle)), axis=1
    )
    ring = QuadMesh(bent, tube.quads)
    circle = ring_at(0).points
    line = Line(numpy.add(circle, (far, 0, 0)), True)

    (made,) = fitted([Part(ring, 1.0)], [walls(ring)], [CutSeam(line, (0, 0))])

    ends = [made.points[loop] for loop in border_loops(made.quads)]
    assert_meet(*ends)


def slanted_sheet(size: int = 9) -> tuple[QuadMesh, Line]:
    # Its rows end slanted on a cut from corner to corner, each in a quad with three vertices there.
    points, quads = quad_sheet(size, size)
    quads = quads[points[quads].mean(axis=1)[:, :2].sum(axis=1) < size]
    used, own = numpy.unique(quads, return_inverse=True)
    mesh = QuadMesh(points[used], own.reshape(-1, 4))
    return mesh, straight((size, 0, 0), (0, size, 0), 200)


def test_without_flat_corners_leaves_fewer_on_the_cut_and_a_sound_mesh():
    mesh, line = slanted_sheet()

    made = without_flat_corners(Part(mesh, 1.0), [line]).mesh

    def flat(each: QuadMesh) -> int:
        grid = Grid.of(each.quads, len(each.points))
        alone = each.points[grid.border & (grid.valence == 2)]
        return int((point_tree(line.points).nearest(alone)[1] < 1).sum())

    assert flat(made) < flat(mesh) / 2
    assert len(border_loops(made.quads)) == 1
    assert (edge_uses(made.quads)[1] <= 2).all()
    assert (numpy.diff(numpy.sort(made.quads, axis=1), axis=1) > 0).all()


def test_without_flat_corners_leaves_the_corners_of_the_part():
    sheet = QuadMesh(*quad_sheet(6, 4))
    sides = [straight((0, 0, 0), (6, 0, 0)), straight((6, 0, 0), (6, 4, 0))]

    made = without_flat_corners(Part(sheet, 1.0), sides)

    assert made.mesh is sheet


def test_without_flat_corners_folds_two_that_meet_on_the_mirror():
    # Both have the vertex in the middle of the cut, which has four quads.
    places = [(0, 0), (1, 0), (2, 0), (3, 0), (1, -1), (0, -2), (1, -2), (2, -2), (3, -2)]
    half = numpy.array([(0, 4, 2, 1), (5, 6, 4, 0), (4, 6, 7, 2), (7, 8, 3, 2)])
    points = numpy.column_stack((places, numpy.zeros(len(places))))
    mirror = Plane(0, 0.0)
    on = points[:, [0]] == 0
    mesh = QuadMesh(*joined(points, half, Seam([mirror], on)))

    made = without_flat_corners(Part(mesh, 1.0, mirror), [straight((-3, 0, 0), (3, 0, 0))]).mesh

    grid = Grid.of(made.quads, len(made.points))
    top = grid.valence[(made.points[:, 1] == 0) & (grid.valence > 0)]
    assert len(made.quads) == 6
    assert sorted(top.tolist()) == [2, 2, 3, 3, 3, 3, 3]


def split(mesh: QuadMesh, quad: int) -> QuadMesh:
    # That quad as two of them, with a vertex in its middle that no other quad has.
    first, second, third, fourth = mesh.quads[quad].tolist()
    middle = len(mesh.points)
    halved = [[first, second, third, middle], [first, middle, third, fourth]]
    return QuadMesh(
        numpy.concatenate((mesh.points, mesh.points[mesh.quads[quad]].mean(axis=0)[None])),
        numpy.concatenate((numpy.delete(mesh.quads, quad, axis=0), halved)),
    )


def quad_sets(mesh: QuadMesh) -> set[frozenset[int]]:
    return {frozenset(quad) for quad in mesh.quads.tolist()}


def test_without_split_quads_joins_two_quads_around_one_vertex():
    sheet = QuadMesh(*quad_sheet(4, 4))

    made = without_split_quads(split(sheet, 5))

    assert quad_sets(made) == quad_sets(sheet)


def test_without_split_quads_joins_quads_that_were_split_again():
    sheet = QuadMesh(*quad_sheet(4, 4))
    twice = split(split(sheet, 5), -1)

    made = without_split_quads(twice)

    assert quad_sets(made) == quad_sets(sheet)


def test_without_split_quads_takes_out_two_quads_back_to_back():
    sheet = QuadMesh(*quad_sheet(4, 4))
    first, second = 6, 12
    one, other = len(sheet.points), len(sheet.points) + 1
    points = numpy.concatenate((sheet.points, [[1.5, 1, 1], [2, 1.5, 1]]))
    back_to_back = [[one, first, other, second], [one, second, other, first]]
    folded = QuadMesh(points, numpy.concatenate((sheet.quads, back_to_back)))

    made = without_split_quads(folded)

    assert quad_sets(made) == quad_sets(sheet)


def test_without_split_quads_leaves_the_corners_of_the_border():
    sheet = QuadMesh(*quad_sheet(4, 4))

    assert without_split_quads(sheet) is sheet


def test_fitted_part_has_no_split_quad_at_the_cut():
    upper, lower = post_in_two(COLUMNS)
    seam = CutSeam(ring_at(0), (0, 1))

    made, _ = fitted(
        [Part(split(upper, 0), 1.0), Part(lower, 1.0)], [walls(upper), walls(lower)], [seam]
    )

    assert len(made.quads) == len(upper.quads)


def test_parted_folds_the_quads_that_stand_on_the_mirror():
    # Two quads on each side, and between them one with a corner on each side.
    points = [(0, 0, 2), (-0.5, 0, 1), (0, 0, 0), (0.5, 0, 1)]
    points += [(-2, 0, 2), (-2, 0, 1), (-2, 0, 0), (2, 0, 2), (2, 0, 1), (2, 0, 0)]
    quads = [(0, 1, 2, 3), (0, 4, 5, 1), (1, 5, 6, 2), (0, 3, 8, 7), (3, 2, 9, 8)]
    mesh = QuadMesh(numpy.array(points, dtype=float), numpy.array(quads))

    made = parted(mesh, MIDDLE)

    assert len(made.quads) == 4
    assert below_mirror(made, MIDDLE).tolist() == [True, True, False, False]
    for side in (made.quads[:2], made.quads[2:]):
        on_mirror = numpy.unique(side[made.points[side][:, :, 0] == 0])
        assert sorted(made.points[on_mirror][:, 2].tolist()) == [0, 1, 2]
    assert (edge_uses(made.quads)[1] <= 2).all()


def test_parted_leaves_a_mesh_with_a_row_on_the_mirror():
    points, quads = quad_sheet(4, 4)
    mesh = QuadMesh(points - (2, 0, 0), quads)

    made = parted(mesh, MIDDLE)

    assert made.quads.tolist() == quads.tolist()
    assert below_mirror(made, MIDDLE).sum() == 8


def test_fitted_sheets_meet_where_only_one_has_a_vertex_on_the_mirror():
    # The other one has the middle of a quad there, and so an odd number of quads along the cut.
    upper, lower = QuadMesh(*quad_sheet(12, 8)), QuadMesh(*quad_sheet(13, 8))
    upper = moved(upper, (-6, 0, 0))
    lower = moved(QuadMesh(lower.points * (12 / 13, 1, 1), lower.quads), (-6, -8, 0))
    seam = CutSeam(straight((-6, 0, 0), (6, 0, 0), 100), (0, 1))

    made = fitted(
        [Part(upper, 1.0, MIDDLE), Part(lower, 1.0, MIDDLE)], [walls(upper), walls(lower)], [seam]
    )

    assert_meet(*(places_on(mesh, seam.line) for mesh in made))
    for mesh in made:
        assert len(border_loops(mesh.quads)) == 1
        assert not folded_vertices(mesh.points, mesh.quads).any()
