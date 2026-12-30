import os
import sys

import numpy
import pytest
from quad_doubles import never
from surface_shapes import cube
from test_engine import pid_gone

from wf_create.runtime.programs import (
    GeometryWorker,
    ProgramCancelled,
    ProgramError,
    run_program,
)


@pytest.fixture
def work(tmp_path):
    folder = tmp_path / "ação"
    folder.mkdir()
    box = cube(12)
    numpy.savez(folder / "box.npz", points=box.points, triangles=box.triangles)
    numpy.savez(
        folder / "nothing.npz",
        points=numpy.zeros((3, 3)),
        triangles=numpy.array([(0, 1, 2)]),
        planes=numpy.empty((0, 3)),
    )
    return folder


# The Python that runs the tests stands in for Blender, unless a real one is given.
FACTORY = "--background --factory-startup --python-exit-code 1 --python"
REAL = os.environ.get("WF_BLENDER")
BLENDER = (REAL, *FACTORY.split()) if REAL else (sys.executable,)


def script(tmp_path, text: str) -> tuple[str, ...]:
    if os.name == "nt":
        pytest.skip("the stand-in Blender is a shell script")
    path = tmp_path / "blender"
    path.write_text(f"#!/bin/sh\n{text}\n")
    path.chmod(0o700)
    return (str(path),)


def test_geometry_worker_does_every_step_in_the_blender_it_opened(work, tmp_path):
    opened = tmp_path / "opened"
    blender = script(tmp_path, f'echo "$$" >> {opened}; exec {sys.executable} "$@"')

    with GeometryWorker(blender, work) as worker:
        for name in ("one", "other"):
            worker.run(["heat", "0", "box.npz", f"{name}.npz"], never)

    assert (work / "one.npz").is_file()
    assert (work / "other.npz").is_file()
    (pid,) = opened.read_text().split()
    assert pid_gone(int(pid))


def test_geometry_worker_answers_one_step_after_the_other(work):
    with GeometryWorker(BLENDER, work) as worker:
        worker.run(["heat", "0", "box.npz", "heat.npz"], never)
        worker.run(["heat", "0", "box.npz", "again.npz"], never)

    assert (work / "again.npz").is_file()


def test_geometry_worker_says_what_is_wrong_with_the_mesh(work):
    with (
        GeometryWorker(BLENDER, work) as worker,
        pytest.raises(ProgramError, match="no surface"),
    ):
        worker.run(["clean", "1000", "nothing.npz", "clean.npz"], never)


def test_geometry_worker_goes_on_after_a_step_that_breaks(work):
    with GeometryWorker(BLENDER, work) as worker:
        with pytest.raises(ProgramError, match=r"heat broke: FileNotFoundError.*missing\.npz"):
            worker.run(["heat", "0", "missing.npz", "heat.npz"], never)
        worker.run(["heat", "0", "box.npz", "heat.npz"], never)

    assert (work / "heat.npz").is_file()


def test_geometry_worker_that_does_not_open_raises(work):
    with (
        pytest.raises(ProgramError, match="could not start"),
        GeometryWorker((str(work / "no_blender"),), work),
    ):
        pass


def test_geometry_worker_cancelled_closes_its_blender(work, tmp_path):
    pid = tmp_path / "pid"
    blender = script(tmp_path, f"echo $$ > {pid}.new; mv {pid}.new {pid}; sleep 30")

    with GeometryWorker(blender, work) as worker, pytest.raises(ProgramCancelled):
        worker.run(["heat", "0", "box.npz", "heat.npz"], pid.exists)

    assert pid_gone(int(pid.read_text()))


def test_geometry_worker_stopped_in_a_step_is_opened_again(work, tmp_path):
    opened = tmp_path / "opened"
    slow = f'echo "$$" >> {opened}; [ $(wc -l < {opened}) = 1 ] && exec sleep 30'
    blender = script(tmp_path, f'{slow}; exec {sys.executable} "$@"')

    def begun() -> bool:
        return opened.is_file() and opened.stat().st_size > 0

    with GeometryWorker(blender, work) as worker:
        with pytest.raises(ProgramCancelled):
            worker.run(["heat", "0", "box.npz", "heat.npz"], begun)
        worker.ready_again()
        worker.run(["heat", "0", "box.npz", "heat.npz"], never)
        worker.ready_again()

    assert (work / "heat.npz").is_file()
    assert len(opened.read_text().split()) == 2


def test_run_program_that_takes_too_long_is_given_up(tmp_path):
    pid = tmp_path / "pid"
    program = script(tmp_path, f"echo $$ > {pid}; exec sleep 30")

    with pytest.raises(ProgramError, match="took too long"):
        run_program(program, tmp_path, never, longest=0.5)

    assert pid_gone(int(pid.read_text()))


def test_run_program_leaves_nothing_in_the_temporary_folder_of_the_user(work):
    code = "import tempfile; open('where.txt', 'w', encoding='utf-8').write(tempfile.gettempdir())"

    run_program((sys.executable, "-c", code), work, never)

    assert (work / "where.txt").read_text(encoding="utf-8") == str(work)
