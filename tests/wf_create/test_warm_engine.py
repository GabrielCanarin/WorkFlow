import sys
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path

import numpy
import pytest
from quad_doubles import ENGINE_FILES, needs_engine
from surface_shapes import ring

from wf_create.core import quads as quad_numbers
from wf_create.runtime import retopology
from wf_create.runtime.programs import ProgramCancelled
from wf_create.runtime.retopology import Drawing, Retopology
from wf_create.runtime.shape_files import ShapeFiles
from wf_create.runtime.warm_engine import WarmEngine
from wf_create.services.corner_steps import corners
from wf_create.services.polylines import Line
from wf_create.services.retopology_steps import clean
from wf_create.services.step_files import SIDE_GUIDES, WHOLE_GUIDES, WIDTH_GUIDES, saved_lines

pytestmark = pytest.mark.blender


def known(path: Path) -> Future[Path]:
    future = Future()
    future.set_result(path)
    return future


def files_of(folder: Path, guides: list[Line]) -> ShapeFiles:
    folder.mkdir()
    surface, paths = (
        ring(48, 24),
        [folder / f"{name}.npz" for name in ("given", "clean", "corners")],
    )
    planes = numpy.empty((0, 3))
    numpy.savez(paths[0], points=surface.points, triangles=surface.triangles, planes=planes)
    clean(1_000, *map(str, paths[:2]))
    corners(1_000, *map(str, paths[1:]))
    lines = {}
    for name in (WIDTH_GUIDES, SIDE_GUIDES, WHOLE_GUIDES):
        lines |= saved_lines(name, guides)
    numpy.savez(folder / "guides.npz", **lines)
    return ShapeFiles(known(paths[1]), known(paths[2]), None, known(folder / "guides.npz"))


def task(shape: ShapeFiles) -> Retopology:
    surface = ring(48, 24)
    given = surface.points, surface.triangles
    return Retopology(*given, 800, (), ENGINE_FILES, Path(), detail=0.5, shape=shape)


@pytest.fixture(autouse=True)
def few_dense_quads(monkeypatch):
    monkeypatch.setattr(quad_numbers, "_DENSE", 1_000)


@pytest.fixture
def engine(tmp_path):
    with WarmEngine((sys.executable,), tmp_path / "work") as opened:
        yield opened


@needs_engine
def test_warm_engine_makes_the_same_quads_one_run_after_the_other(engine, tmp_path):
    turn = numpy.linspace(0, 2 * numpy.pi, 60)
    top = Line(numpy.stack((numpy.cos(turn), numpy.sin(turn), numpy.full(60, 0.4)), axis=1), True)
    shape = files_of(tmp_path / "shape", [top])

    first = engine.start(task(shape)).result()
    second = engine.start(task(shape)).result()

    assert len(first.faces) == pytest.approx(800, rel=0.1)
    assert (first.points == second.points).all()
    assert (first.faces == second.faces).all()


@needs_engine
def test_warm_engine_asks_the_known_shape_of_a_drawn_mesh_for_its_sides(
    engine, tmp_path, monkeypatch
):
    # It says already what was drawn on one side only.
    asked = []
    monkeypatch.setattr(retopology, "saved_twin", lambda *_: asked.append(True))
    shape = replace(files_of(tmp_path / "shape", []), twin=known(tmp_path / "twin.npz"))
    (tmp_path / "twin.npz").touch()
    line = numpy.array([(1.4, 0, 0), (1.38, 0.2, 0), (1.35, 0.35, 0)])

    engine.start(replace(task(shape), drawing=Drawing.of([(line, False)]))).result()

    assert asked


def test_warm_engine_begun_again_drops_the_run_before(engine, tmp_path):
    shape = files_of(tmp_path / "shape", [])
    waiting = ShapeFiles(Future(), shape.corners, None, shape.guides)

    first = engine.start(task(waiting))
    engine.start(task(waiting))

    assert isinstance(first.exception(), ProgramCancelled)


def test_warm_engine_closed_stops_what_it_runs(tmp_path):
    with WarmEngine((sys.executable,), tmp_path / "work") as engine:
        never = Future()
        running = engine.start(task(ShapeFiles(never, never, None, never)))

    assert isinstance(running.exception(), ProgramCancelled)


def test_warm_engine_leaves_its_blenders_open_for_the_first_run(engine, tmp_path, monkeypatch):
    # Somebody else may be at work in them until then.
    opened = []
    for worker in engine.workers:
        monkeypatch.setattr(worker, "ready_again", lambda: opened.append(True))
    never = Future()
    waiting = task(ShapeFiles(never, never, None, never))

    engine.start(waiting)
    before = len(opened)
    engine.start(waiting)

    assert before == 0
    assert len(opened) == len(engine.workers)
