from pathlib import Path

import numpy
import pytest
from surface_shapes import flat
from test_reflow_pieces import pieces_of, sheets

from wf_create.core.mirror import Plane
from wf_create.reflow import groups
from wf_create.reflow.by_hand import ByHand
from wf_create.reflow.notes import Notes
from wf_create.reflow.seat import Seat
from wf_create.runtime.heat import Strokes
from wf_create.runtime.path_run import PathQuads, PathTask
from wf_create.runtime.retopology import Drawing
from wf_create.services.polylines import Line
from wf_create.services.step_files import loaded

pytestmark = pytest.mark.blender

# A level sheet around the origin, and so many quads that each is one unit long.
SIDE = 40
_QUAD = numpy.array([[0, 1, 2, 3]])
COUNT = SIDE**2
MIRROR = Plane(0, 0.0)


def sheet() -> tuple[numpy.ndarray, numpy.ndarray]:
    points, triangles = flat(SIDE, SIDE)
    return points - (SIDE / 2, SIDE / 2, 0), triangles


def along_x(start: float, end: float, y: float = 0.0) -> Line:
    x = numpy.linspace(start, end, 30)
    return Line(numpy.stack((x, numpy.full(30, y), numpy.zeros(30)), axis=1))


def painted(hot: numpy.ndarray, points: numpy.ndarray) -> Strokes:
    up = numpy.tile((0.0, 0.0, 1.0), (len(points), 1))
    return Strokes(up, numpy.stack((hot, hot), axis=1).astype(float), points)


def test_by_hand_of_a_mesh_nobody_drew_on_is_nothing():
    points, triangles = sheet()

    by_hand = ByHand.of(PathTask(points, triangles, COUNT, (), Path()))

    assert not by_hand
    assert by_hand.strokes is None
    assert by_hand.drawing is None


def test_by_hand_of_a_painted_mesh_knows_where_the_paint_is():
    points, triangles = sheet()
    strokes = Strokes(points, numpy.ones((len(points), 2)))

    task = PathTask(points, triangles, COUNT, (), Path(), detail=0.5, strokes=strokes)
    by_hand = ByHand.of(task)

    assert by_hand
    assert by_hand.strokes.places is points


def test_by_hand_of_a_mesh_that_keeps_every_quad_alike_has_no_paint():
    points, triangles = sheet()
    strokes = Strokes(points, numpy.ones((len(points), 2)))

    task = PathTask(points, triangles, COUNT, (), Path(), detail=0.0, strokes=strokes)

    assert not ByHand.of(task)


def test_by_hand_gives_back_the_lines_it_was_given():
    points, triangles = sheet()
    drawing = Drawing.of([(numpy.eye(3), True), (numpy.ones((2, 3)), False)])

    given = ByHand.of(PathTask(points, triangles, COUNT, (), Path(), drawing=drawing)).drawing

    assert (given.points == drawing.points).all()
    assert given.ends.tolist() == [3, 5]
    assert given.closed.tolist() == [True, False]


def test_by_hand_seated_puts_what_is_on_a_mirrored_mesh_on_both_sides():
    # A line counts wherever it is, and paint where the quads are made.
    points, _ = sheet()
    lines = [along_x(5, 10, y=2), along_x(-10, -5, y=7)]
    hot = (points[:, 0] > 5) | (points[:, 1] > 15)

    seated = ByHand(lines, painted(hot, points)).seated(Seat(), (MIRROR,))

    middles = [line.points.mean(axis=0).round(3).tolist() for line in seated.lines]
    assert sorted(middles) == [[-7.5, 2, 0], [-7.5, 7, 0], [7.5, 2, 0], [7.5, 7, 0]]
    places, heat = seated.strokes.places, seated.strokes.paint[:, 1]
    assert (heat == ((numpy.abs(places[:, 0]) > 5) | (places[:, 1] > 15))).all()


def test_by_hand_one_side_is_what_was_put_on_both():
    lines = ByHand([along_x(5, 10), along_x(0, 7, y=3)]).seated(Seat(), (MIRROR,))

    kept = lines.one_side((MIRROR,)).lines

    assert [line.points[[0, -1], 0].tolist() for line in kept] == [[5, 10], [0, 7]]


def test_a_line_beside_another_piece_leads_only_the_one_it_is_on(tmp_path, monkeypatch):
    # Two sheets of different groups, a third of a quad from each other.
    tasks = []
    monkeypatch.setattr(groups, "groups_at_once", lambda: 2)
    monkeypatch.setattr(
        groups,
        "run_path",
        lambda task, *_: tasks.append(task) or PathQuads(numpy.zeros((4, 3)), _QUAD, ""),
    )
    pieces = pieces_of(sheets((0, 0, 0), (10.3, 3, 0)))
    line = Line(numpy.array([(9.9, y, 0.0) for y in (4, 6, 8, 9)]))
    task = PathTask(*pieces.mesh, 200, (), tmp_path, drawing=ByHand([line]).drawing)

    groups.quads_of_groups(pieces, task, 200, tmp_path, Notes(lambda _: None))

    assert len(tasks) == 2
    for task in tasks:
        own = task.points[:, 0].min() == 0
        assert (task.drawing is not None) == own


def test_by_hand_on_pieces_goes_where_the_pieces_are_laid_out():
    # Two sheets on top of each other, with a line on each.
    pieces = pieces_of(sheets((0, 0, 0), (0, 0, 3)))
    lower, upper = (Line(numpy.array([(2.0, 5, z), (8, 5, z)])) for z in (0, 3))
    points = pieces.points
    hot = points[:, 2] > 1

    moved = ByHand([lower, upper], painted(hot, points)).on_pieces(pieces)

    first, second = (line.points.mean(axis=0) for line in moved.lines)
    assert numpy.linalg.norm(first - second) > 5
    places, triangles = pieces.laid_out
    for middle, piece in ((first, 0), (second, 1)):
        corners = places[triangles[pieces.piece == piece]].reshape(-1, 3)
        assert (corners.min(axis=0) - 1e-6 < middle).all()
        assert (middle < corners.max(axis=0) + 1e-6).all()
    assert (moved.strokes.places == places).all()
    assert moved.strokes.paint[:, 1].tolist() == (pieces.own_points[0] == 1).tolist()


def told(folder: Path, by_hand: ByHand, count: int = COUNT, **known) -> dict[str, numpy.ndarray]:
    # The file of the two sides of the sheet, once it is told what was asked for by hand.
    points, triangles = sheet()
    nothing = numpy.zeros(len(points), dtype=bool)
    twin = {"alike": True, "turn": 0.0, "place": 0.0, "apart": nothing} | known
    numpy.savez(folder / "clean.npz", points=points, triangles=triangles)
    numpy.savez(folder / "twin.npz", **twin)
    by_hand.told_apart(folder / "twin.npz", folder / "clean.npz", count)
    return loaded(str(folder / "twin.npz"))


@pytest.mark.parametrize("kind", ["lines", "paint"])
def test_told_apart_leaves_sides_that_were_asked_for_the_same_alone(tmp_path, kind):
    points, _ = sheet()
    same = {
        "lines": ByHand([along_x(5, 10), along_x(-10, -5)]),
        "paint": ByHand(strokes=painted(numpy.abs(points[:, 0]) > 15, points)),
    }

    found = told(tmp_path, same[kind])

    assert found["alike"]
    assert not found["apart"].any()
    assert "side" not in found


@pytest.mark.parametrize("side", [1, -1])
def test_told_apart_makes_the_side_nobody_drew_on(tmp_path, side):
    found = told(tmp_path, ByHand([along_x(side * 10, side * 13)]))

    x = sheet()[0][:, 0]
    assert found["alike"]
    assert found["side"] == -side
    assert found["alone"].any()
    assert (side * x[found["alone"]] > 0).all()
    assert not found["apart"].any()


def test_told_apart_makes_the_side_nobody_painted(tmp_path):
    points, _ = sheet()
    near = numpy.linalg.norm(points - (12, 0, 0), axis=1) < 5

    found = told(tmp_path, ByHand(strokes=painted(near, points)))

    assert found["side"] == -1
    assert (found["alone"] == near).all()


def test_told_apart_takes_no_notice_of_an_edge_that_is_a_little_off(tmp_path):
    points, _ = sheet()
    # The two halves of a stroke, one of them half a quad farther out.
    off = numpy.where(points[:, 0] > 0, 0.5, 0)
    hot = numpy.abs(points[:, 0]) - off > 9.8

    found = told(tmp_path, ByHand(strokes=painted(hot, points)))

    assert hot[points[:, 0] > 0].sum() < hot[points[:, 0] < 0].sum()
    assert "side" not in found


def test_told_apart_with_another_line_on_each_side_gives_both_quads_of_their_own(tmp_path):
    lines = [along_x(14, 15, y=-15), along_x(-15, -14, y=15)]

    found = told(tmp_path, ByHand(lines), count=4 * COUNT)

    points = sheet()[0]
    assert found["alike"]
    assert "side" not in found
    apart = points[found["apart"]]
    for x, y in ((14.5, -15), (-14.5, -15), (14.5, 15), (-14.5, 15)):
        assert numpy.linalg.norm(apart - (x, y, 0), axis=1).min() < 1


def test_told_apart_of_a_large_part_works_the_shape_as_one(tmp_path):
    found = told(tmp_path, ByHand([along_x(3, 19, y=y) for y in (-12, 0, 12)]))

    assert not found["alike"]
    assert not found["apart"].any()


def test_told_apart_looks_across_a_turned_plane(tmp_path):
    # Turned back by that much, Y is what the sides are the reflection of each other along.
    line = Line(along_x(10, 13).points[:, [1, 0, 2]])

    found = told(tmp_path, ByHand([line]), turn=-90.0)

    points = sheet()[0]
    assert found["side"] == -1
    assert (points[found["alone"], 1] > 0).all()


def test_told_apart_leaves_sides_that_were_never_alike(tmp_path):
    found = told(tmp_path, ByHand([along_x(10, 13)]), alike=False)

    assert "alone" not in found
