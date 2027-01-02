import sys
from concurrent.futures import Future
from pathlib import Path

import numpy
import pytest
from quad_doubles import ENGINE_FILES, needs_engine
from reflow_blocks import block_of, cells
from reflow_wires import ball_with_ring

from wf_create.core.heat import RELIEF_HEIGHTS
from wf_create.reflow import maker
from wf_create.reflow.faults import faults
from wf_create.reflow.guides.drawn import Drawn
from wf_create.reflow.maker import Maker
from wf_create.reflow.notes import Notes
from wf_create.reflow.quad_mesh import QuadMesh
from wf_create.reflow.steps import Body
from wf_create.reflow.tubes.bare import Bare
from wf_create.reflow.tubes.lay import LaidTube
from wf_create.runtime.heat import Strokes
from wf_create.runtime.path_run import PathTask
from wf_create.runtime.programs import ProgramError
from wf_create.runtime.retopology import Drawing
from wf_create.runtime.shape_run import CleanShape
from wf_create.services.polylines import Line
from wf_create.services.step_files import loaded, saved_lines
from wf_create.services.surface_topology import halves

BLOCK = block_of(cells((-2, 2), (-2, 2), (-2, 2)))
COUNT = len(BLOCK.quads)
FEW = [Line(numpy.array([(-2.0, 0, 2), (2, 0, 2)]))]


def known(value) -> Future:
    done: Future = Future()
    done.set_result(value)
    return done


class Engine:
    # Lays the quads the block is made of, and remembers how it was asked.
    workers = (None, None, None)

    def __init__(self, folder: Path) -> None:
        self.asked: list[tuple[int, Drawn]] = []
        self.stopped = False
        self.heat = folder / "heat.npz"
        levels = numpy.full((len(BLOCK.points), len(RELIEF_HEIGHTS)), 0.5)
        mesh = {"points": BLOCK.points, "triangles": halves(BLOCK.quads)}
        numpy.savez(self.heat, levels=levels, **mesh)

    def begin(self, *_) -> None:
        pass

    def stop(self) -> None:
        self.stopped = True

    def laid(self, _job, asked: int, guides: Drawn) -> QuadMesh:
        self.asked.append((asked, guides))
        return BLOCK


class KnownShape:
    # Everything about the block is known already.
    def __init__(self, folder: Path, closed: float | None) -> None:
        self._folder, self._closed = folder, closed
        self.needed = COUNT
        points, triangles = BLOCK.points, halves(BLOCK.quads)
        mesh = {"points": points, "triangles": triangles, "detailed": points}
        numpy.savez(folder / "clean.npz", **mesh)
        numpy.savez(folder / "corners.npz", **mesh, **saved_lines("corner", []))
        apart = numpy.zeros(len(points), dtype=bool)
        numpy.savez(folder / "twin.npz", alike=True, turn=0.0, place=0.0, apart=apart)

    def begin(self, *_) -> None:
        pass

    def clean(self, count: int) -> CleanShape:
        return CleanShape(known(self._folder / "clean.npz"), COUNT, count, False, self._closed)

    def corners(self, *_) -> Future[Path]:
        return known(self._folder / "corners.npz")

    def twin(self, *_) -> Future[Path]:
        return known(self._folder / "twin.npz")


@pytest.fixture
def made(tmp_path, monkeypatch):
    # What comes out when the tries leave so many things wrong, or break.
    engine, shapes = Engine(tmp_path), []

    def of(*wrong: int | Exception, closed: float | None = None, bare: Bare | None = None, **drawn):
        left = list(wrong)

        def body(shape, mesh, _forms, _notes) -> Body:
            shapes.append(shape)
            now = left.pop(0)
            if isinstance(now, Exception):
                raise now
            moved = QuadMesh(mesh.points * (len(wrong) - len(left)), mesh.quads)
            return Body(shape, moved, now)

        monkeypatch.setattr(maker, "finished_body", body)
        monkeypatch.setattr(maker, "WarmEngine", lambda *_: Opened(engine))
        monkeypatch.setattr(maker, "Laying", lambda *_: engine)
        monkeypatch.setattr(maker, "ShapeRun", lambda *_: Opened(KnownShape(tmp_path, closed)))
        monkeypatch.setattr(maker, "without_tubes", lambda *_: bare)
        monkeypatch.setattr(maker, "few_lines", lambda *_: FEW)
        monkeypatch.setattr(maker, "all_lines", lambda *_, **__: Drawn([], [], []))
        mesh = BLOCK.points, drawn.pop("triangles", halves(BLOCK.quads))
        task = PathTask(*mesh, COUNT, (sys.executable,), Path("engine"), detail=0.5, **drawn)
        with Maker(task, tmp_path, Notes(lambda _: None)) as opened:
            return opened.made()

    of.engine, of.shapes = engine, shapes
    return of


class Opened:
    def __init__(self, what) -> None:
        self._what = what

    def __enter__(self):
        return self._what

    def __exit__(self, *_) -> None:
        pass


def test_maker_stops_at_the_first_try_with_nothing_wrong(made):
    result = made(3, 0)

    assert result.mesh.points == pytest.approx(BLOCK.points * 2)
    assert [asked for asked, _ in made.engine.asked] == [COUNT, round(COUNT * 1.015)]
    assert not result.hard


def test_maker_tries_the_other_guides_last_and_keeps_the_least_wrong(made):
    result = made(3, 2, 5)

    assert result.mesh.points == pytest.approx(BLOCK.points * 2)
    assert [len(guides.lines) for _, guides in made.engine.asked] == [1, 1, 0]


def test_maker_asks_only_once_for_a_hard_shape(made):
    result = made(3, 0, closed=0.3)

    assert result.hard
    assert len(made.engine.asked) == 1


def test_maker_asks_only_once_for_a_shape_with_a_hundred_things_wrong(made):
    result = made(150, 0)

    assert result.mesh.points == pytest.approx(BLOCK.points)
    assert len(made.engine.asked) == 1


def test_maker_goes_on_after_a_try_that_breaks(made):
    result = made(ProgramError("no flow"), 1, ProgramError("no flow"))

    assert result.mesh.points == pytest.approx(BLOCK.points * 2)


def test_maker_whose_tries_all_break_says_why(made):
    with pytest.raises(ProgramError, match="no flow"):
        made(*[ProgramError("no flow")] * 3)


def test_maker_leads_the_rows_along_the_line_of_the_user_and_knows_its_side(made, tmp_path):
    line = numpy.array([(1.0, -1.5, 2), (1, 1.5, 2)])

    made(0, drawing=Drawing.of([(line, False)]))

    ((_, guides),) = made.engine.asked
    assert guides.lines[0].points[:, 0] == pytest.approx(numpy.ones(len(guides.lines[0].points)))
    # Most of so small a block is beside the line, so its sides are not alike any more.
    assert not loaded(str(tmp_path / "twin.npz"))["alike"]


@pytest.mark.parametrize("cut_out", [False, True])
def test_maker_works_a_part_cut_out_on_one_side_as_one_that_is_not_alike(made, tmp_path, cut_out):
    # The block is open on one of its sides, as if something there had been cut off.
    closed = halves(BLOCK.quads)
    there = (BLOCK.points[closed][:, :, 0] == 2).all(axis=1)

    made(0, triangles=closed[~there], cut_out=cut_out)

    assert loaded(str(tmp_path / "twin.npz"))["alike"] == (not cut_out)


def test_maker_keeps_a_small_circle_of_the_user_for_the_end(made):
    turn = numpy.linspace(0, 2 * numpy.pi, 40)
    circle = numpy.stack((numpy.cos(turn), numpy.sin(turn), numpy.full(40, 2.0)), axis=1)

    made(0, drawing=Drawing.of([(circle, True)]))

    ((_, guides),) = made.engine.asked
    assert [len(line.points) for line in guides.lines] == [len(FEW[0].points)]
    assert [line.closed for line in made.shapes[0].circles] == [True]


def test_maker_lays_rows_of_the_sizes_the_user_painted(made):
    ways = BLOCK.points / 2
    paint = numpy.ones((len(ways), 2))

    made(0)
    made(0, strokes=Strokes(ways, paint))

    plain, painted = made.shapes
    assert plain.sizes is None
    assert (painted.sizes.at(BLOCK.points)[-1] < 0).all()


def test_maker_keeps_tubes_that_would_take_all_the_quads_in_the_body(made, monkeypatch):
    points = BLOCK.points
    bare = Bare(points, halves(BLOCK.quads), points, (points, halves(BLOCK.quads)), [])
    monkeypatch.setattr(maker, "laid_tubes", lambda *_: [LaidTube(BLOCK, *[None] * 2)])

    result = made(0, bare=bare)

    assert not result.tubes.any()
    assert not made.engine.stopped


@needs_engine
def test_maker_lays_a_wire_as_a_tube_of_its_own(tmp_path, few_dense_quads):
    points, triangles = ball_with_ring()
    task = PathTask(points / 10, triangles, 400, (sys.executable,), ENGINE_FILES, detail=0.75)

    with Maker(task, tmp_path, Notes(lambda _: None)) as opened:
        result = opened.made()

    assert result.tubes.max() == 1
    assert 0.1 < (result.tubes > 0).mean() < 0.7
    assert not faults(result.mesh, result.borders, result.tubes).any()
