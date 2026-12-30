import sys
from pathlib import Path

import numpy
import pytest
from quad_doubles import ENGINE_FILES, needs_engine
from reflow_blocks import block_of, cells
from surface_shapes import cube, flat, plate, ring

from wf_create.core.mirror import Plane
from wf_create.reflow import path
from wf_create.reflow.faults import faults
from wf_create.reflow.maker import Made
from wf_create.reflow.notes import Notes
from wf_create.reflow.path import finished_quads, run
from wf_create.reflow.quad_mesh import QuadMesh, edge_uses
from wf_create.runtime.heat import Strokes
from wf_create.runtime.path_run import PathQuads, PathTask
from wf_create.runtime.programs import ProgramError
from wf_create.runtime.retopology import Drawing, Quads
from wf_create.services.polylines import point_tree, reflected
from wf_create.services.surface_topology import face_normals, halves

# A block of quads one unit wide, around the origin.
BLOCK = block_of(cells((-2, 2), (-2, 2), (-2, 2)))
NO_BORDERS = numpy.zeros((0, 3))


def task(mesh: QuadMesh = BLOCK, **more) -> PathTask:
    given = {
        "count": len(mesh.quads),
        "blender": (sys.executable,),
        "engine_files": Path("engine"),
        "detail": 0.75,
        "relief": 0.5,
    }
    return PathTask(mesh.points, halves(mesh.quads), **given | more)


@pytest.fixture
def maker(monkeypatch):
    # Stands in for everything between the sound mesh and the check of the quads.
    asked = []

    def that_gives(quads_for, *, hard: bool = False) -> list[PathTask]:
        class StandIn:
            def __init__(self, task, *_) -> None:
                asked.append(task)

            def __enter__(self):
                return self

            def __exit__(self, *_) -> None:
                pass

            def made(self) -> Made:
                mesh = quads_for(asked[-1])
                tubes = numpy.zeros(len(mesh.quads), dtype=int)
                return Made(mesh, tubes, len(BLOCK.quads), NO_BORDERS, apart=False, hard=hard)

        monkeypatch.setattr(path, "Maker", StandIn)
        return asked

    return that_gives


def on_the_shape(task: PathTask) -> QuadMesh:
    return QuadMesh(task.points, BLOCK.quads)


def with_a_hole(task: PathTask) -> QuadMesh:
    return QuadMesh(task.points, BLOCK.quads[1:])


def quads_of(asked: PathTask, folder: Path, notes: Notes | None = None) -> QuadMesh:
    return finished_quads(asked, folder, notes or Notes(lambda _: None))


def test_finished_quads_lie_where_the_mesh_was(tmp_path, maker):
    asked = maker(on_the_shape)
    far = QuadMesh(BLOCK.points * 1000 + 1e6, BLOCK.quads)

    made = quads_of(task(far), tmp_path)

    assert made.points == pytest.approx(far.points)
    # The steps saw it in the middle and about one unit large.
    assert numpy.abs(asked[0].points).max() < 1


def test_finished_quads_of_a_mirrored_mesh_are_alike_to_the_last_digit(tmp_path, maker):
    random = numpy.random.default_rng(1)

    def shaken(task: PathTask) -> QuadMesh:
        moves = random.uniform(-0.02, 0.02, BLOCK.points.shape)
        nearest = point_tree(task.points).nearest(BLOCK.points[:, [1, 2, 0]] / 4)[0]
        return QuadMesh(task.points[nearest] + moves, BLOCK.quads)

    asked = maker(shaken)
    plane = Plane(1, 0.0)

    made = quads_of(task(planes=(plane,)), tmp_path)

    assert asked[0].planes == (Plane(0, 0.0),)
    assert point_tree(made.points).nearest(reflected(made.points, plane))[1].max() < 1e-12
    assert numpy.ptp(made.points, axis=0) == pytest.approx((4, 4, 4), abs=0.4)


def test_finished_quads_know_what_was_drawn_where_the_shape_is_worked(tmp_path, maker):
    # The shape is moved, turned and made smaller, and what is on the kept side is on both.
    asked, far = maker(on_the_shape), BLOCK.points * 1000 + 1e6
    line = numpy.array([(2.0, 1, -1), (2, 1, 1)]) * 1000 + 1e6
    ways = numpy.tile((0.0, 1.0, 0.0), (len(far), 1))
    strokes = Strokes(ways, numpy.ones((len(far), 2)))
    drawn = {"drawing": Drawing.of([(line, False)]), "strokes": strokes}

    quads_of(task(QuadMesh(far, BLOCK.quads), planes=(Plane(1, 1e6, 1),), **drawn), tmp_path)

    (told,) = asked
    size = numpy.ptp(told.points, axis=0).max() / 4
    ends = told.drawing.points / size
    assert sorted(ends[:, 0].round(6).tolist()) == [-1, -1, 1, 1]
    assert numpy.abs(ends[:, 2]) == pytest.approx(numpy.full(4, 2.0))
    assert (told.strokes.facing[:, 0] == numpy.sign(told.strokes.places[:, 0] + 1e-9)).mean() > 0.5
    assert set(numpy.abs(told.strokes.facing[:, 0]).tolist()) == {1.0}


def test_finished_quads_are_smoothed_as_much_as_the_user_asked(tmp_path, maker):
    maker(on_the_shape)
    bumpy = BLOCK.points * (1 + 0.1 * (numpy.arange(len(BLOCK.points)) % 2))[:, None]
    mesh = QuadMesh(bumpy, BLOCK.quads)

    plain, smooth = (quads_of(task(mesh, smooth=share), tmp_path).points for share in (0.0, 1.0))

    def bumps(points: numpy.ndarray) -> float:
        edges = points[BLOCK.quads] - points[numpy.roll(BLOCK.quads, 1, axis=1)]
        return float(numpy.linalg.norm(edges, axis=2).std())

    assert plain == pytest.approx(bumpy)
    assert bumps(smooth) < 0.8 * bumps(plain)


def test_run_leaves_the_paint_on_the_quads(tmp_path, maker):
    maker(on_the_shape)
    heat = (BLOCK.points[:, 0] > 0).astype(float)
    ways = BLOCK.points / numpy.linalg.norm(BLOCK.points, axis=1).clip(1e-9)[:, None]
    strokes = Strokes(ways, numpy.stack((numpy.ones_like(heat), heat), axis=1))
    task(strokes=strokes).save(tmp_path)

    run(tmp_path)

    found = PathQuads.load(tmp_path)
    assert (found.paint[:, 1] == (found.points[:, 0] > 0)).all()


def test_finished_quads_leave_out_two_quads_on_the_same_corners(tmp_path, maker):
    def with_a_flake(task: PathTask) -> QuadMesh:
        first = len(task.points)
        flake = numpy.array([[0, 1, 2, 3], [3, 2, 1, 0]]) + first
        points = numpy.concatenate((task.points, task.points[BLOCK.quads[0]] * 1.01))
        return QuadMesh(points, numpy.concatenate((BLOCK.quads, flake)))

    maker(with_a_flake)
    notes = Notes(lambda _: None)

    made = quads_of(task(), tmp_path, notes)

    assert len(made.quads) == len(BLOCK.quads)
    assert len(made.points) == len(BLOCK.points)
    assert "2 loose flakes" in notes.text


def test_finished_quads_with_a_hole_are_compared_with_the_engine_alone(
    tmp_path, maker, monkeypatch
):
    maker(with_a_hole)
    plain = []

    def alone(asked, *_):
        plain.append(asked)
        return Quads(asked.points, BLOCK.quads, None)

    monkeypatch.setattr(path, "retopologize", alone)

    made = quads_of(task(), tmp_path)

    assert len(made.quads) == len(BLOCK.quads)
    assert plain[0].target_quads == len(BLOCK.quads)
    assert (plain[0].detail, plain[0].relief) == (0.75, 0.5)


def test_finished_quads_with_a_hole_stay_when_the_engine_alone_breaks(tmp_path, maker, monkeypatch):
    maker(with_a_hole)

    def broken(*_):
        raise ProgramError("no quads")

    monkeypatch.setattr(path, "retopologize", broken)
    notes = Notes(lambda _: None)

    made = quads_of(task(), tmp_path, notes)

    assert len(made.quads) == len(BLOCK.quads) - 1
    assert "the engine alone broke: no quads" in notes.text


@pytest.mark.parametrize("step", ["_without_flakes", "_with_exact_sides", "_checked"])
def test_finished_quads_are_kept_when_a_step_after_them_breaks(tmp_path, maker, monkeypatch, step):
    maker(on_the_shape)

    def broken(*_):
        raise ZeroDivisionError("nothing there")

    monkeypatch.setattr(path, step, broken)
    notes = Notes(lambda _: None)

    made = quads_of(task(planes=(Plane(0, 0.0),)), tmp_path, notes)

    assert len(made.quads) == len(BLOCK.quads)
    assert "ZeroDivisionError: nothing there" in notes.text


@pytest.mark.parametrize("kind", ["no quads", "no places"])
def test_finished_quads_that_cannot_be_used_are_refused(tmp_path, maker, kind):
    def useless(task: PathTask) -> QuadMesh:
        if kind == "no quads":
            return QuadMesh(task.points, BLOCK.quads[:0])
        return QuadMesh(task.points * numpy.nan, BLOCK.quads)

    maker(useless)

    with pytest.raises(ProgramError, match="no quads that can be used"):
        quads_of(task(middle=0.0), tmp_path)


def test_finished_quads_of_a_part_are_not_compared(tmp_path, maker, monkeypatch):
    asked = maker(with_a_hole)
    monkeypatch.setattr(path, "retopologize", None)

    made = quads_of(task(middle=5.0), tmp_path)

    assert len(made.quads) == len(BLOCK.quads) - 1
    assert asked[0].points == pytest.approx(BLOCK.points)


def test_finished_quads_of_nothing_say_why(tmp_path):
    flat_mesh = PathTask(
        numpy.zeros((3, 3)), numpy.array([(0, 1, 2)]), 100, (sys.executable,), Path("engine")
    )

    with pytest.raises(ValueError, match="no surface"):
        quads_of(flat_mesh, tmp_path)


@needs_engine
def test_run_gives_a_ring_quads_with_nothing_wrong(tmp_path, few_dense_quads):
    surface = ring(48, 24)
    asked = PathTask(
        surface.points, surface.triangles, 500, (sys.executable,), ENGINE_FILES, detail=0.75
    )
    asked.save(tmp_path)

    run(tmp_path)

    made = PathQuads.load(tmp_path)
    assert not faults(QuadMesh(made.points, made.faces)).any()
    assert 400 < len(made.faces) < 650
    from_middle = numpy.linalg.norm(made.points[:, :2], axis=1)
    assert numpy.hypot(from_middle - 1, made.points[:, 2]) == pytest.approx(0.4, abs=0.05)
    assert "try 1: 0 wrong" in made.notes


@needs_engine
def test_run_of_two_sheets_keeps_them_apart(tmp_path):
    points, triangles = flat(20, 20)
    both = numpy.concatenate((points, numpy.add(points, (0, 0, 0.5))))
    numbers = numpy.concatenate((triangles, triangles + len(points)))
    PathTask(both, numbers, 200, (sys.executable,), ENGINE_FILES).save(tmp_path)

    run(tmp_path)

    made = PathQuads.load(tmp_path)
    heights = made.points[made.faces][:, :, 2]
    assert numpy.ptp(heights, axis=1).max() < 0.1
    assert sorted(numpy.unique(numpy.round(heights, 1))) == [0, 0.5]
    assert (edge_uses(made.faces)[1] <= 2).all()
    assert "worked as 2 pieces in 2 groups" in made.notes


def test_finished_quads_of_loose_pieces_leave_out_one_without_a_surface(tmp_path, monkeypatch):
    # Two sheets, and a triangle whose corners lie in a row.
    (points, triangles), row = flat(20, 20), numpy.array([(0, 0, 9), (1, 0, 9), (2, 0, 9)])
    both = numpy.concatenate((points, numpy.add(points, (0, 0, 5)), row))
    numbers = [triangles + at for at in (0, len(points))]
    numbers = numpy.concatenate((*numbers, numpy.array([(0, 1, 2)]) + 2 * len(points)))
    asked = PathTask(both, numbers, 200, (sys.executable,), Path("engine"))
    seen = []

    def laid(pieces, *_) -> QuadMesh:
        seen.append(pieces)
        return BLOCK

    monkeypatch.setattr(path, "quads_of_groups", laid)

    quads_of(asked, tmp_path)

    assert len(seen[0].areas) == 2


@needs_engine
def test_run_of_two_alike_sides_with_a_fin_between_them_gives_the_fin_two_walls(tmp_path):
    (points, triangles), (sheet, faces) = plate(), flat(20, 20)
    fin = points[:, [2, 0, 1]] + (0.025, -5, 2)
    sheets = [sheet - (10, 10, below) for below in (0, 6)]
    first = numpy.cumsum([0, len(sheet), len(sheet)])
    numbers = [part + at for part, at in zip((faces, faces, triangles), first, strict=True)]
    PathTask(
        numpy.concatenate((*sheets, fin)),
        numpy.concatenate(numbers),
        900,
        (sys.executable,),
        ENGINE_FILES,
        (Plane(0, 0.0),),
    ).save(tmp_path)

    run(tmp_path)

    made = PathQuads.load(tmp_path)
    above = made.faces[made.points[made.faces][:, :, 2].min(axis=1) > 1]
    area = face_normals(made.points, halves(above))[1].sum()
    assert area == pytest.approx(2 * 100, rel=0.1)
    assert not faults(QuadMesh(made.points, above)).crossings


@needs_engine
def test_run_of_a_sheet_and_a_thin_plate_gives_the_plate_both_walls(tmp_path):
    (points, triangles), (sheet, faces) = plate(), flat(10, 10)
    both = numpy.concatenate((points, numpy.add(sheet, (0, 0, -5))))
    numbers = numpy.concatenate((triangles, faces + len(points)))
    PathTask(both, numbers, 400, (sys.executable,), ENGINE_FILES).save(tmp_path)

    run(tmp_path)

    made = PathQuads.load(tmp_path)
    above = made.faces[made.points[made.faces][:, :, 2].mean(axis=1) > -1]
    assert (edge_uses(above)[1] == 2).all()
    heights = made.points[above][:, :, 2].mean(axis=1)
    walls = [(numpy.abs(heights - height) < 0.01).sum() for height in (0, -0.05)]
    assert walls[0] == walls[1] > 80
    assert 320 < len(made.faces) < 480
    assert "quads are laid on one wall of 1 panes" in made.notes


@needs_engine
def test_run_of_a_thin_plate_alone_gives_it_both_walls(tmp_path):
    PathTask(*plate(), 200, (sys.executable,), ENGINE_FILES).save(tmp_path)

    run(tmp_path)

    made = PathQuads.load(tmp_path)
    assert not faults(QuadMesh(made.points, made.faces)).any()
    assert 160 < len(made.faces) < 240
    assert "quads are laid on one wall of 1 panes" in made.notes


@needs_engine
def test_run_of_sheets_with_a_screw_gives_the_screw_a_few_quads(tmp_path):
    (one, faces), screw = flat(10, 10), cube(12)
    small = numpy.add(screw.points - screw.points.mean(axis=0), (5, 5, 4))
    points = numpy.concatenate((one, numpy.add(one, (0, 0, -5)), small))
    parts = (faces, faces + len(one), screw.triangles + 2 * len(one))
    task = PathTask(points, numpy.concatenate(parts), 200, (sys.executable,), ENGINE_FILES)
    task.save(tmp_path)

    run(tmp_path)

    made = PathQuads.load(tmp_path)
    above = made.faces[made.points[made.faces][:, :, 2].mean(axis=1) > 1]
    assert 6 <= len(above) <= 24
    assert (edge_uses(above)[1] == 2).all()
    assert 160 < len(made.faces) < 240
    assert "1 tiny pieces" in made.notes
