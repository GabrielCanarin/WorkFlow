import numpy
import pytest
from quad_sheets import quad_sheet
from reflow_shapes import straight
from reflow_tubes import COLUMNS, ROWS, dented, irregular, open_tube, ring_at

from wf_create.core.mirror import Plane
from wf_create.reflow.cuts.borders import (
    Part,
    border_along,
    running_beside,
    with_count,
    with_even_borders,
    without_notches,
)
from wf_create.reflow.cuts.corners import with_corners
from wf_create.reflow.quad_mesh import QuadMesh
from wf_create.services.polylines import Line, point_tree, reflected
from wf_create.services.surface_gaps import border_loops
from wf_create.services.surface_grid import Grid

pytestmark = pytest.mark.blender

LOW, HIGH = ring_at(0), ring_at(ROWS)
MIDDLE = Plane(0, 0.0)


def sizes(mesh: QuadMesh) -> list[int]:
    return sorted(map(len, border_loops(mesh.quads)))


def is_alike(mesh: QuadMesh) -> bool:
    used = mesh.points[numpy.unique(mesh.quads)]
    return bool(point_tree(used).nearest(reflected(used, MIDDLE))[1].max() < 1e-6)


def farthest(points: numpy.ndarray, others: numpy.ndarray) -> float:
    # Between the ones that belong together, whichever of them is the first.
    def around(places: numpy.ndarray) -> numpy.ndarray:
        return places[numpy.argsort(numpy.arctan2(places[:, 0], places[:, 1]))]

    points, others = around(points), around(others)
    return min(
        float(numpy.linalg.norm(points - numpy.roll(others, turn, axis=0), axis=1).max())
        for turn in range(len(others))
    )


def sheet(across: int = 12, along: int = 8) -> QuadMesh:
    return QuadMesh(*quad_sheet(across, along))


def test_border_along_a_closed_cut_is_the_loop_there():
    tube = open_tube()

    border = border_along(tube, HIGH)

    assert len(border) == COLUMNS
    assert tube.points[border][:, 2] == pytest.approx(ROWS)


def test_border_along_an_open_cut_goes_from_its_start_to_its_end():
    border = border_along(sheet(), straight((0, 8, 0), (12, 8, 0)))

    places = sheet().points[border]
    assert places[:, 0] == pytest.approx(numpy.arange(13))
    assert places[:, 1] == pytest.approx(8)


@pytest.mark.parametrize("count", [COLUMNS - 4, COLUMNS - 2, COLUMNS, COLUMNS + 2, COLUMNS + 6])
def test_with_count_gives_one_border_as_many_vertices_as_asked(count):
    made = with_count(Part(open_tube(), 1.0), HIGH, count)

    assert len(border_along(made.mesh, HIGH)) == count
    assert len(border_along(made.mesh, LOW)) == COLUMNS
    assert (Grid.of(made.mesh.quads, len(made.mesh.points)).uses <= 2).all()


@pytest.mark.parametrize("count", [COLUMNS - 4, COLUMNS + 2, COLUMNS + 4])
def test_with_count_stays_alike_across_the_mirror(count):
    made = with_count(Part(open_tube(), 1.0, MIDDLE), HIGH, count)

    assert len(border_along(made.mesh, HIGH)) == count
    assert is_alike(made.mesh)


def test_with_count_along_an_open_cut_keeps_the_corners():
    line = straight((0, 8, 0), (12, 8, 0))

    made = with_count(Part(sheet(), 1.0), line, 15)

    border = border_along(made.mesh, line)
    assert len(border) == 15
    assert made.mesh.points[border][[0, -1]] == pytest.approx(line.points[[0, -1]])


@pytest.mark.parametrize("mirror", [None, MIDDLE])
def test_running_beside_keeps_every_vertex_close_to_one_of_the_other_side(mirror):
    # As many on both sides, but the other one is more crowded at the back of the tube.
    tube = open_tube()
    border = border_along(tube, HIGH)
    angle = numpy.arctan2(*tube.points[border][:, [0, 1]].T)
    squeezed = angle + 0.9 * numpy.sin(angle)
    radius = numpy.linalg.norm(tube.points[border][:, :2], axis=1).mean()
    beside = numpy.stack(
        (radius * numpy.sin(squeezed), radius * numpy.cos(squeezed), angle * 0 + ROWS), axis=1
    )

    made = running_beside(Part(tube, 1.0, mirror), HIGH, beside)

    points = made.mesh.points[border_along(made.mesh, HIGH)]
    assert len(points) == len(beside)
    assert farthest(points, beside) < 0.7 * farthest(tube.points[border], beside)
    assert mirror is None or is_alike(made.mesh)


def test_with_even_borders_runs_a_row_from_one_odd_border_to_the_other():
    tube = open_tube(columns=15)

    made = with_even_borders(Part(tube, 1.0), [HIGH])

    assert sizes(made.mesh) == [16, 16]


def test_with_even_borders_makes_no_row_that_goes_there_and_back_on_the_mirror():
    # Its first column is on the mirror, and across from it is the middle of a quad.
    tube = open_tube(columns=15)
    part = Part(QuadMesh(tube.points[:, [1, 0, 2]], tube.quads), 1.0, MIDDLE)

    made = with_even_borders(part, [HIGH])

    assert (Grid.of(made.mesh.quads, len(made.mesh.points)).uses <= 2).all()
    assert is_alike(made.mesh)


def test_with_even_borders_leaves_even_ones():
    part = Part(open_tube(), 1.0)

    assert with_even_borders(part, [LOW, HIGH]) is part


@pytest.mark.parametrize("way", [1, -1])
def test_without_notches_fills_the_corner_the_engine_left_out(way):
    whole = sheet(6, 6)
    corner = int(numpy.flatnonzero((whole.points[whole.quads] == (6, 6, 0)).all(axis=2).any(1))[0])
    notched = QuadMesh(whole.points, numpy.delete(whole.quads, corner, axis=0))
    sides = straight((0, 6, 0), (6, 6, 0)), straight((6, 6, 0), (6, 0, 0))
    around = Line(numpy.concatenate([side.points for side in sides])[::way])

    made = without_notches(Part(notched, 1.0), around)

    assert len(made.mesh.quads) == len(whole.quads)
    assert sizes(made.mesh) == sizes(whole)
    places = made.mesh.points[numpy.unique(made.mesh.quads)]
    assert numpy.linalg.norm(places - (6, 6, 0), axis=1).min() < 0.1


def test_without_notches_fills_the_one_across_the_mirror_as_well():
    whole = sheet(8, 6)
    middle = QuadMesh(whole.points - (4, 0, 0), whole.quads)
    centres = middle.points[middle.quads].mean(axis=1)
    notched = (numpy.abs(centres[:, 0]) == 3.5) & (centres[:, 1] == 5.5)
    part = Part(QuadMesh(middle.points, middle.quads[~notched]), 1.0, MIDDLE)
    sides = straight((2, 6, 0), (4, 6, 0)), straight((4, 6, 0), (4, 0, 0))

    made = without_notches(part, Line(numpy.concatenate([side.points for side in sides])))

    assert len(made.mesh.quads) == len(whole.quads)
    assert is_alike(made.mesh)


def test_without_notches_leaves_a_border_that_weaves_around_the_cut():
    # One with an extra edge there, as where a corner is missing, but not as far from the cut.
    whole, cut = sheet(6, 6), straight((0, 6, 0), (6, 6, 0))
    beside = [
        int(numpy.linalg.norm(whole.points - place, axis=1).argmin())
        for place in ((2, 6, 0), (3, 6, 0), (4, 6, 0))
    ]
    points = numpy.concatenate((whole.points, [(2, 6.4, 0), (3, 6.4, 0)]))
    added = [(beside[0], beside[1], len(points) - 1, len(points) - 2)]
    points[beside[1], 1] = 5.4
    woven = Part(QuadMesh(points, numpy.concatenate((whole.quads, added))), 1.0)

    assert without_notches(woven, cut) is woven


def test_with_corners_puts_a_vertex_on_every_end_of_a_cut():
    # The cuts end a little beside the vertices, and an odd number of quads from each other.
    tube = open_tube()
    own = tube.points[border_along(tube, LOW)]
    ends = own[[2, 9]] + (0, 0, 0.1)
    lines = [Line(numpy.stack((ends[0], ends[1]))), Line(numpy.stack((ends[1], ends[0])))]

    made = with_corners(Part(tube, 1.0), lines)

    border = border_along(made.mesh, LOW)
    at = [int(numpy.linalg.norm(made.mesh.points[border] - end, axis=1).argmin()) for end in ends]
    assert made.mesh.points[border][at] == pytest.approx(ends)
    assert (at[1] - at[0]) % 2 == 0


def test_irregular_tube_gets_its_column_away_from_what_is_irregular():
    tube = dented(open_tube(), [(0, ROWS - 2)])

    made = with_count(Part(tube, 1.0), HIGH, COLUMNS + 2)

    new = made.mesh.points[len(tube.points) :]
    near = tube.points[irregular(tube)]
    near = near[(near[:, 2] > 1) & (near[:, 2] < ROWS - 0.5)]
    assert point_tree(near).nearest(new)[1].min() > 2
