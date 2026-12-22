import collections
import math
import os
import shutil
import stat
from pathlib import Path

import pytest
from test_engine import pid_gone

import wf_create
from wf_create.core.quads import TriangleMesh
from wf_create.runtime.quad_engine import (
    QuadEngine,
    QuadEngineCancelled,
    QuadEngineError,
    programs_folder,
)

ENGINE_FILES = Path(wf_create.__file__).parent / "quad_engine"
BUILT = programs_folder(ENGINE_FILES).is_dir()
REQUIRED = "WF_REQUIRE_QUAD_ENGINE" in os.environ

needs_engine = pytest.mark.skipif(
    not BUILT and not REQUIRED,
    reason="run scripts/build_retopology_engine.py to test the real engine",
)


def torus(around: int = 96, across: int = 48) -> TriangleMesh:
    points = []
    for i in range(around):
        for j in range(across):
            a, b = math.tau * i / around, math.tau * j / across
            ring = 1 + 0.4 * math.cos(b)
            points.append((ring * math.cos(a), ring * math.sin(a), 0.4 * math.sin(b)))
    triangles = []
    for i in range(around):
        for j in range(across):
            p, q = i * across, (i + 1) % around * across
            k = (j + 1) % across
            triangles += [(p + j, q + j, q + k), (p + j, q + k, p + k)]
    return TriangleMesh(tuple(points), tuple(triangles))


def silent(_progress: float, _message: str) -> None:
    pass


def never() -> bool:
    return False


@needs_engine
def test_quadrangulate_closed_mesh_gives_only_quads_near_the_target(tmp_path):
    result = QuadEngine(ENGINE_FILES).quadrangulate(
        torus(), 2_000, tmp_path / "ação", silent, never
    )

    edges = collections.Counter(
        frozenset((face[i], face[(i + 1) % 4])) for face in result.faces for i in range(4)
    )
    assert {len(face) for face in result.faces} == {4}
    assert set(edges.values()) == {2}
    assert len(result.faces) == pytest.approx(2_000, rel=0.06)
    distances = [abs(math.hypot(math.hypot(x, y) - 1, z) - 0.4) for x, y, z in result.vertices]
    assert max(distances) < 0.01


@needs_engine
def test_quadrangulate_twice_gives_the_same_mesh(tmp_path):
    engine = QuadEngine(ENGINE_FILES)
    folders = [tmp_path / "first", tmp_path / "second"]

    first, second = (
        engine.quadrangulate(torus(), 1_000, folder, silent, never) for folder in folders
    )

    assert first == second


@pytest.fixture
def scripted_engine(tmp_path):
    # Stands in for the compiled programs, to reach the paths the real ones do not take.
    if os.name == "nt":
        pytest.skip("the stand-in programs are shell scripts")

    def build(script: str, *, executable: bool = True) -> QuadEngine:
        files = tmp_path / "files"
        folder = programs_folder(files)
        folder.mkdir(parents=True)
        for name in ("flow.json", "matching.json", "setup.txt"):
            shutil.copyfile(ENGINE_FILES / name, files / name)
        for name in ("quadwild", "quad_from_patches"):
            program = folder / name
            program.write_text(f"#!/bin/sh\n{script}\n")
            program.chmod(stat.S_IRWXU if executable else stat.S_IRUSR | stat.S_IWUSR)
        return QuadEngine(files)

    return build


def test_quadrangulate_failed_program_reports_its_last_words(scripted_engine, tmp_path):
    engine = scripted_engine("echo broken mesh; exit 3")

    with pytest.raises(QuadEngineError, match="broken mesh"):
        engine.quadrangulate(torus(8, 6), 100, tmp_path / "work", silent, never)


PREPARE = "for kind in obj sharp rosy; do echo > mesh_rem.$kind; done"
TRIANGLE = "printf 'v 0 0 0\\nv 1 0 0\\nv 0 1 0\\nf 1 2 3\\n'"
RESULT = "layout_rem_p0_0_quadrangulation_smooth.obj"


def steps(prepare: str = PREPARE, trace: str = "", place: str = "") -> str:
    return f"""case "$2" in
1) {prepare or ":"} ;;
2) {trace or ":"} ;;
0) {place or ":"} ;;
esac"""


@pytest.mark.parametrize(
    ("script", "message"),
    [
        (steps(prepare=""), "prepare the surface"),
        (steps(prepare="echo > mesh_rem.obj"), "prepare the surface"),
        (steps(), "trace the flow"),
        (steps(trace="echo > layout_rem_p0.obj"), "trace the flow: the result has no faces"),
        (steps(trace=f"{TRIANGLE} > layout_rem_p0.obj"), "place the quads"),
        (
            steps(trace=f"{TRIANGLE} > layout_rem_p0.obj", place=f"echo > {RESULT}"),
            "place the quads: the result has no faces",
        ),
    ],
)
def test_quadrangulate_step_without_a_result_names_the_step(
    scripted_engine, tmp_path, script, message
):
    engine = scripted_engine(script)

    with pytest.raises(QuadEngineError, match=message):
        engine.quadrangulate(torus(8, 6), 100, tmp_path / "work", silent, never)


def test_quadrangulate_reports_each_step_in_order(scripted_engine, tmp_path):
    engine = scripted_engine(
        steps(trace=f"{TRIANGLE} > layout_rem_p0.obj", place=f"{TRIANGLE} > {RESULT}")
    )
    reports = []

    engine.quadrangulate(
        torus(8, 6), 100, tmp_path / "work", lambda *report: reports.append(report), never
    )

    assert reports == [
        (0.0, "Preparing the surface"),
        (0.5, "Tracing the flow"),
        (0.9, "Placing the quads"),
    ]


def test_quadrangulate_ignores_the_result_of_an_earlier_run(scripted_engine, tmp_path):
    engine = scripted_engine(steps(trace=f"{TRIANGLE} > layout_rem_p0.obj"))
    work = tmp_path / "work"
    work.mkdir()
    (work / RESULT).write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")

    with pytest.raises(QuadEngineError, match="place the quads"):
        engine.quadrangulate(torus(8, 6), 100, work, silent, never)


@pytest.mark.parametrize("error", [None, ZeroDivisionError])
def test_quadrangulate_interrupted_stops_the_program(scripted_engine, tmp_path, error):
    engine = scripted_engine("echo $$ > pid.new; mv pid.new pid; sleep 30")
    pid = tmp_path / "work" / "pid"

    def interrupt() -> bool:
        if pid.exists() and error:
            raise error
        return pid.exists()

    with pytest.raises(error or QuadEngineCancelled):
        engine.quadrangulate(torus(8, 6), 100, tmp_path / "work", silent, interrupt)

    assert pid_gone(int(pid.read_text()))


def test_quadrangulate_program_that_cannot_start_raises(scripted_engine, tmp_path):
    engine = scripted_engine("exit 0")
    program = programs_folder(tmp_path / "files") / "quadwild"
    program.write_bytes(b"\x7fELF not a program")

    with pytest.raises(QuadEngineError, match="could not start"):
        engine.quadrangulate(torus(8, 6), 100, tmp_path / "work", silent, never)


def test_quadrangulate_restores_the_permission_lost_in_the_zip(scripted_engine, tmp_path):
    engine = scripted_engine("echo it ran; exit 3", executable=False)

    with pytest.raises(QuadEngineError, match="it ran"):
        engine.quadrangulate(torus(8, 6), 100, tmp_path / "work", silent, never)


def test_quadrangulate_without_programs_says_so(tmp_path):
    with pytest.raises(QuadEngineError, match="not part of this build"):
        QuadEngine(tmp_path).quadrangulate(torus(8, 6), 100, tmp_path / "work", silent, never)
