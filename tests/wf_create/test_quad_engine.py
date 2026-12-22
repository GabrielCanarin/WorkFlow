import collections
import math

import pytest
from quad_doubles import (
    ENGINE_FILES,
    RESULT,
    TRIANGLE,
    needs_engine,
    never,
    silent,
    steps,
    torus,
)
from test_engine import pid_gone

from wf_create.runtime.quad_engine import (
    QuadEngine,
    QuadEngineCancelled,
    QuadEngineError,
    programs_folder,
)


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


def test_quadrangulate_failed_program_reports_its_last_words(scripted_engine, tmp_path):
    engine = scripted_engine("echo broken mesh; exit 3")

    with pytest.raises(QuadEngineError, match="broken mesh"):
        engine.quadrangulate(torus(8, 6), 100, tmp_path / "work", silent, never)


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
