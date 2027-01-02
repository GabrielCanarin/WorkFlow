import shutil
import sys
from dataclasses import replace

import numpy
import pytest
from quad_doubles import never, silent, torus

from wf_create.core.mirror import Plane
from wf_create.runtime import reflow
from wf_create.runtime.heat import Strokes
from wf_create.runtime.path_run import PathQuads, Stage
from wf_create.runtime.programs import ProgramCancelled, ProgramError
from wf_create.runtime.reflow import can_reflow, retopologize_best
from wf_create.runtime.retopology import Cuts, Drawing, Quads, Retopology

CUTS = Cuts.of([(numpy.zeros((2, 3)), False, (False, False, False))])
MADE = PathQuads(numpy.eye(4, 3), numpy.array([[0, 1, 2, 3]]), "all of it")


def task(tmp_path, **more) -> Retopology:
    mesh = torus(12, 6)
    points, triangles = numpy.array(mesh.vertices), numpy.array(mesh.triangles)
    work = tmp_path / "ação" / "run"
    return Retopology(
        points, triangles, 300, (sys.executable,), tmp_path, work, detail=0.5, relief=0.25, **more
    )


@pytest.fixture
def asked(monkeypatch):
    # What the path is asked, by a stand-in that gives the same quads for everything.
    tasks = []

    def run(asked, folder, _cancelled, _seen):
        assert folder.is_dir()
        tasks.append(asked)
        return MADE

    monkeypatch.setattr(reflow, "run_path", run)
    return tasks


def test_retopologize_best_gives_the_quads_of_the_path(tmp_path, asked):
    job = task(tmp_path, planes=(Plane(1, 0.25, -1),))

    result = retopologize_best(job, silent, never)

    assert result.points is MADE.points
    assert result.faces is MADE.faces
    assert result.prepared is None
    (told,) = asked
    names = ("points", "triangles", "blender", "engine_files", "planes", "detail", "relief")
    assert all(getattr(told, name) is getattr(job, name) for name in names)
    assert told.count == 300
    assert told.exact
    assert told.middle is None


def test_retopologize_best_without_a_target_asks_for_what_the_shape_needs(tmp_path, asked):
    retopologize_best(replace(task(tmp_path), target_quads=None), silent, never)

    assert asked[0].count is None


def test_retopologize_best_leaves_only_the_notes_of_the_run(tmp_path, asked):
    job = task(tmp_path)

    retopologize_best(job, silent, never)

    assert [file.name for file in job.work.parent.iterdir()] == ["reflow-last.txt"]
    assert (job.work.parent / "reflow-last.txt").read_text() == "all of it"


def test_retopologize_best_moves_the_bar_with_the_stages_of_the_path(tmp_path, monkeypatch):
    def run(_task, _folder, cancelled, seen):
        for stage in (Stage.CLEAN, Stage.LINES, Stage.ROWS, Stage.QUADS, Stage.CHECK):
            seen(stage)
            cancelled()
        return MADE

    monkeypatch.setattr(reflow, "run_path", run)
    shown = []

    retopologize_best(task(tmp_path), lambda *told: shown.append(told), never)

    places = [place for place, _ in shown]
    assert places == sorted(places)
    assert places[-1] >= 0.95
    assert list(dict.fromkeys(message for _, message in shown)) == [
        "Cleaning the mesh",
        "Finding the lines of the shape",
        "Straightening the rows",
        "Placing the quads",
        "Checking the result",
    ]


@pytest.mark.parametrize("kind", [ProgramError, OSError, KeyError])
def test_retopologize_best_when_the_path_fails_uses_the_engine_alone(tmp_path, monkeypatch, kind):
    def broken(*_):
        raise kind("a step broke")

    plain, asked = Quads(numpy.zeros((4, 3)), numpy.array([[3, 2, 1, 0]]), None), []
    monkeypatch.setattr(reflow, "run_path", broken)
    monkeypatch.setattr(reflow, "retopologize", lambda job, *_: asked.append(job) or plain)
    job = task(tmp_path)

    result = retopologize_best(job, silent, never)

    assert result is plain
    assert asked == [job]
    assert [file.name for file in job.work.parent.iterdir()] == ["reflow-last.txt"]
    assert (job.work.parent / "reflow-last.txt").read_text().strip("'") == "a step broke"


def test_retopologize_best_of_cuts_that_fail_says_so_instead_of_a_whole_mesh(tmp_path, monkeypatch):
    def broken(*_):
        raise ProgramError("a step broke")

    monkeypatch.setattr(reflow, "run_path", broken)
    monkeypatch.setattr(reflow, "retopologize", lambda *_: pytest.fail("made whole"))

    with pytest.raises(ProgramError, match="Move the cuts a little"):
        retopologize_best(task(tmp_path, cuts=CUTS), silent, never)


def test_retopologize_best_gives_the_part_of_every_quad(tmp_path, monkeypatch):
    in_parts = replace(MADE, parts=numpy.zeros(1, dtype=int))
    monkeypatch.setattr(reflow, "run_path", lambda *_: in_parts)

    assert retopologize_best(task(tmp_path, cuts=CUTS), silent, never).parts is in_parts.parts


def test_retopologize_best_cancelled_deletes_the_files(tmp_path, monkeypatch):
    def cancelled(*_):
        raise ProgramCancelled("Cancelled.")

    monkeypatch.setattr(reflow, "run_path", cancelled)
    job = task(tmp_path)

    with pytest.raises(ProgramCancelled):
        retopologize_best(job, silent, never)

    assert not job.work.exists()


def test_can_reflow_a_mesh_with_one_mirror(tmp_path):
    assert can_reflow(task(tmp_path, planes=(Plane(1, 0.0, 1),)))


def test_can_reflow_not_a_mesh_with_more_mirrors(tmp_path):
    assert not can_reflow(task(tmp_path, planes=(Plane(0, 0.0, 1), Plane(1, 0.0, 1))))


@pytest.mark.parametrize(
    "drawn",
    [
        {"strokes": Strokes(numpy.zeros((4, 3)), numpy.zeros((4, 2)))},
        {"drawing": Drawing.of([(numpy.zeros((2, 3)), False)])},
        {"smooth": 0.5},
        {"cuts": CUTS},
    ],
    ids=["paint", "lines", "smooth", "cuts"],
)
def test_retopologize_best_tells_the_path_what_the_user_drew_and_changed(tmp_path, asked, drawn):
    retopologize_best(task(tmp_path, **drawn), silent, never)

    (told,) = asked
    assert all(getattr(told, name) is value for name, value in drawn.items())


def test_retopologize_best_gives_the_paint_back_on_the_quads(tmp_path, monkeypatch):
    painted = replace(MADE, paint=numpy.ones((4, 2)))
    monkeypatch.setattr(reflow, "run_path", lambda *_: painted)

    assert retopologize_best(task(tmp_path), silent, never).paint is painted.paint


def test_retopologize_best_keeps_the_quads_when_the_notes_cannot_be_written(tmp_path, asked):
    job = task(tmp_path)
    (job.work.parent / "reflow-last.txt").mkdir(parents=True)

    result = retopologize_best(job, silent, never)

    assert result.faces is MADE.faces


def test_retopologize_best_leaves_the_folder_of_the_engine_alone_to_it(tmp_path, monkeypatch):
    # Windows may hold on to the folder of a run that broke.
    def broken(_task, folder, *_):
        (folder / "held").touch()
        raise ProgramError("a step broke")

    monkeypatch.setattr(reflow, "run_path", broken)
    monkeypatch.setattr(reflow.shutil, "rmtree", lambda *_, **__: None)
    monkeypatch.setattr(reflow, "retopologize", lambda job, *_: job.work.mkdir(parents=True))

    retopologize_best(task(tmp_path), silent, never)


def test_retopologize_best_on_a_full_disk_says_so(tmp_path, asked, monkeypatch):
    usage = shutil.disk_usage(tmp_path)
    monkeypatch.setattr(reflow.shutil, "disk_usage", lambda _: usage._replace(free=10**8))

    with pytest.raises(ProgramError, match="disk is almost full"):
        retopologize_best(task(tmp_path), silent, never)

    assert not asked
