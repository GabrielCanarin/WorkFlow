import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from quad_doubles import never
from test_engine import pid_gone

import wf_create
from wf_create.runtime.processes import process_options
from wf_create.runtime.programs import run_program

ADDON = Path(wf_create.__file__).parent

FINDS = f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(ADDON.parent)!r})
from wf_create.runtime.programs import run_program
"""
# The path of an add-on that waits for a program of its own, and what starts the worker.
WAITS = f"""{FINDS}
from concurrent.futures import ThreadPoolExecutor
from threading import Event

def run(folder):
    code = "import os, time; open('inner', 'w').write(str(os.getpid())); time.sleep(60)"
    program, stopped = (sys.executable, "-c", code), Event()
    with ThreadPoolExecutor(1) as beside:
        try:
            beside.submit(run_program, program, folder, stopped.is_set).result()
        finally:
            stopped.set()
"""
# The path of an add-on whose own Blender does not end by itself.
CLOSES = f"""{FINDS}
from wf_create.runtime.programs import GeometryWorker

def run(folder):
    waits = (sys.executable, "-c", "import time; time.sleep(60)")
    with GeometryWorker(waits, folder) as worker:
        pid = worker._process.pid
    (folder / "ended").write_text(str(pid))
"""
STARTS = f"""{FINDS}
run_program((sys.executable, sys.argv[1], "--"), Path.cwd(), lambda: False)
"""


def written(file: Path, timeout: float = 10.0) -> int:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if file.is_file() and (told := file.read_text()):
            return int(told)
        time.sleep(0.05)
    raise AssertionError(f"{file.name} was not written")


@pytest.fixture
def addon(tmp_path):
    # The worker as it is, in an add-on with that path.
    folder = tmp_path / "ação" / "addon"
    (folder / "reflow").mkdir(parents=True)
    (folder / "runtime").mkdir()
    for package in ("", "reflow", "runtime"):
        (folder / package / "__init__.py").touch()
    for file in ("reflow_worker.py", "runtime/processes.py"):
        (folder / file).write_text((ADDON / file).read_text())

    def with_path(text: str) -> Path:
        (folder / "reflow" / "path.py").write_text(text)
        return folder / "reflow_worker.py"

    return with_path


def test_reflow_worker_runs_the_path_in_its_folder(tmp_path, addon):
    worker = addon("def run(folder):\n    (folder / 'made').touch()\n")

    run_program((sys.executable, worker, "--"), tmp_path, never)

    assert (tmp_path / "made").is_file()


def test_reflow_worker_leaves_the_path_nothing_to_wait_for(tmp_path, addon):
    # It listens there itself: on Windows a library that only asks what that place is would wait.
    worker = addon(
        "import os\ndef run(folder):\n    os.read(0, 1)\n    (folder / 'made').touch()\n"
    )

    run_program((sys.executable, worker, "--"), tmp_path, never, longest=10)

    assert (tmp_path / "made").is_file()


def test_reflow_worker_can_end_a_program_while_it_listens_for_its_own_end(tmp_path, addon):
    worker = addon(CLOSES)

    run_program((sys.executable, worker, "--"), tmp_path, never, longest=30)

    assert (tmp_path / "ended").is_file()


@pytest.mark.skipif(os.name == "nt", reason="asks the system about a process the Linux way")
def test_reflow_worker_ends_with_the_one_that_started_it(tmp_path, addon):
    worker = addon(WAITS)
    starter = subprocess.Popen(
        (sys.executable, "-c", STARTS, worker), cwd=tmp_path, **process_options()
    )
    inner = written(tmp_path / "inner")

    starter.kill()
    starter.wait()

    assert pid_gone(inner)


@pytest.mark.skipif(os.name != "nt", reason="elsewhere they end once their work is done")
def test_reflow_worker_that_is_killed_takes_its_programs_with_it(tmp_path, addon):
    worker = addon(WAITS.replace("; time.sleep", "; held = open('held', 'w'); time.sleep"))
    killed = subprocess.Popen(
        (sys.executable, worker, "--"), cwd=tmp_path, stdin=subprocess.PIPE, **process_options()
    )
    written(tmp_path / "inner")

    killed.kill()
    killed.wait()

    # Windows deletes no file a program still has open.
    time.sleep(2)
    (tmp_path / "held").unlink()
