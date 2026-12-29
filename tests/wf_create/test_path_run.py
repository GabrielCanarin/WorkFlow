import sys
import time
from pathlib import Path

import numpy
import pytest
from quad_doubles import never, torus
from test_engine import pid_gone

from wf_create.core.mirror import Plane
from wf_create.runtime import path_run
from wf_create.runtime.path_run import PathTask, Stage, run_path, tell_stage, told_stage
from wf_create.runtime.programs import ProgramCancelled, ProgramError

# Gives back the first two triangles of what it is asked as one quad.
ANSWERS = """
from pathlib import Path
import numpy
given = numpy.load("mesh.npz")
Path("notes.txt").write_text("nothing special")
numpy.savez("quads.npz", points=given["points"][:4], faces=numpy.array([[0, 1, 2, 3]]))
"""


@pytest.fixture
def folder(tmp_path):
    folder = tmp_path / "ação"
    folder.mkdir()
    return folder


@pytest.fixture
def worker(tmp_path, monkeypatch):
    def with_script(script: str) -> None:
        file = tmp_path / "worker.py"
        file.write_text(script)
        monkeypatch.setattr(path_run, "_WORKER", file)

    return with_script


def task(**more) -> PathTask:
    mesh = torus(12, 6)
    points, triangles = numpy.array(mesh.vertices), numpy.array(mesh.triangles)
    given = {"count": 300, "blender": (sys.executable,), "engine_files": path_run.Path("engine")}
    return PathTask(points, triangles, **given | more)


def unheard(_stage: Stage) -> None:
    pass


@pytest.mark.parametrize(
    "more",
    [
        {},
        {"count": None, "planes": (Plane(1, 0.25, -1), Plane(2, 0.5))},
        {"detail": 0.75, "relief": 0.5, "middle": 0.125, "exact": False},
    ],
    ids=["plain", "mirrors", "part"],
)
def test_path_task_saved_and_loaded_is_the_same(folder, more):
    asked = task(**more)

    asked.save(folder)
    found = PathTask.load(folder)

    names = [name for name in vars(asked) if name not in {"points", "triangles"}]
    assert [getattr(found, name) for name in names] == [getattr(asked, name) for name in names]
    assert (found.points == asked.points).all()
    assert (found.triangles == asked.triangles).all()


def test_told_stage_gives_what_was_told_last(folder):
    before = told_stage(folder)
    tell_stage(folder, Stage.QUADS)
    tell_stage(folder, Stage.ROWS)

    assert before is Stage.CLEAN
    assert told_stage(folder) is Stage.ROWS


def test_told_stage_stays_as_it_was_while_the_file_is_being_replaced(folder, monkeypatch):
    def locked(*_, **__):
        raise PermissionError

    monkeypatch.setattr(Path, "read_text", locked)

    assert told_stage(folder, Stage.QUADS) is Stage.QUADS


def test_run_path_gives_the_quads_of_the_worker(folder, worker):
    worker(ANSWERS)
    asked = task()

    made = run_path(asked, folder, never, unheard)

    assert made.faces.tolist() == [[0, 1, 2, 3]]
    assert made.points == pytest.approx(asked.points[:4])
    assert made.notes == "nothing special"


def test_run_path_tells_every_stage_once(folder, worker):
    stages = "import time\nfrom pathlib import Path\nfor stage in ('lines', 'lines', 'rows'):\n"
    stages += "    Path('stage.txt').write_text(stage)\n    time.sleep(0.2)\n"
    worker(stages + ANSWERS)
    seen = []

    run_path(task(), folder, never, seen.append)

    assert seen == [Stage.CLEAN, Stage.LINES, Stage.ROWS]


@pytest.mark.parametrize(
    ("script", "reason"),
    [("raise SystemExit('no surface')", "no surface"), ("", "without quads")],
    ids=["stops", "gives nothing"],
)
def test_run_path_of_a_worker_that_fails_says_why(folder, worker, script, reason):
    worker(script)

    with pytest.raises(ProgramError, match=reason):
        run_path(task(), folder, never, unheard)


def test_run_path_cancelled_stops_the_worker(folder, worker):
    worker("import os, time\nopen('pid', 'w').write(str(os.getpid()))\ntime.sleep(60)\n")
    told = folder / "pid"

    with pytest.raises(ProgramCancelled):
        run_path(task(), folder, lambda: told.is_file() and bool(told.read_text()), unheard)

    pid, deadline = int(told.read_text()), time.monotonic() + 5
    while not pid_gone(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert pid_gone(pid)


def test_tell_stage_that_cannot_be_written_is_let_go(folder):
    tell_stage(folder, Stage.LINES)
    (folder / "stage.txt.tmp").mkdir()

    tell_stage(folder, Stage.ROWS)

    assert told_stage(folder) is Stage.LINES
