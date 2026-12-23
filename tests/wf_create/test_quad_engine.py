import collections
import math

import numpy
import pytest
from quad_doubles import (
    CORNERS,
    ENGINE_FILES,
    RESULT,
    TRACED,
    TRIANGLE,
    needs_engine,
    never,
    quadrangulate,
    steps,
    torus,
)
from test_engine import pid_gone

from wf_create.core.quads import Layout, TriangleMesh
from wf_create.runtime.quad_engine import (
    QuadEngine,
    QuadEngineCancelled,
    QuadEngineError,
    programs_folder,
)


@needs_engine
def test_quadrangulate_closed_mesh_gives_only_quads_near_the_target(tmp_path):
    result = quadrangulate(QuadEngine(ENGINE_FILES), torus(), 2_000, tmp_path / "ação", never)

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

    first, second = (quadrangulate(engine, torus(), 1_000, folder, never) for folder in folders)

    assert first == second


def test_quadrangulate_failed_program_reports_its_last_words(scripted_engine, tmp_path):
    engine = scripted_engine("echo broken mesh; exit 3")

    with pytest.raises(QuadEngineError, match="broken mesh"):
        quadrangulate(engine, torus(8, 6), 100, tmp_path / "work", never)


@pytest.mark.parametrize(
    ("script", "message"),
    [
        (steps(rebuild=""), "prepare the surface"),
        (steps(rebuild="echo > mesh_rem.obj"), "prepare the surface: the result has no faces"),
        (steps(), "trace the flow"),
        (steps(trace="echo > layout_rem_p0.obj"), "trace the flow: the result has no faces"),
        (steps(trace=TRACED), "place the quads"),
        (
            steps(trace=TRACED, place=f"echo > {RESULT}"),
            "place the quads: the result has no faces",
        ),
    ],
)
def test_quadrangulate_step_without_a_result_names_the_step(
    scripted_engine, tmp_path, script, message
):
    engine = scripted_engine(script)

    with pytest.raises(QuadEngineError, match=message):
        quadrangulate(engine, torus(8, 6), 100, tmp_path / "work", never)


def test_rebuild_does_not_ask_for_the_flow_the_plugin_draws(scripted_engine, tmp_path):
    engine = scripted_engine(steps(rebuild=f"{TRIANGLE} > mesh_rem.obj"))

    engine.rebuild(torus(8, 6), 100, tmp_path / "work", never)

    assert "compute_field 0\n" in (tmp_path / "work/rebuild.txt").read_text()


def test_trace_gives_the_engine_the_lines_and_directions_of_the_layout(scripted_engine, tmp_path):
    engine = scripted_engine(steps(trace=TRACED))
    mesh = TriangleMesh(((0, 0, 0), (1, 0, 0), (0, 1, 0)), ((0, 1, 2),))

    engine.trace(Layout(mesh, ((1, 0, 2),), ((0.6, 0.8, 0.0),)), tmp_path / "work", never)

    assert (tmp_path / "work/layout.sharp").read_text() == "1\n1,0,2\n"
    assert (tmp_path / "work/layout.rosy").read_text() == "1\n4\n0.600000 0.800000 0.000000\n"


def test_trace_carries_the_sizes_to_the_triangles_it_leaves(scripted_engine, tmp_path):
    # The engine moved the second vertex and added a fourth one beside the third.
    traced = "printf 'v 0 0 0\\nv 0.9 0 0\\nv 0 1 0\\nv 0.1 1 0\\nf 1 2 3\\nf 2 4 3\\n'"
    patches = "printf '2\\n0\\n1\\n' > layout_rem_p0.patch; " + CORNERS
    engine = scripted_engine(steps(trace=f"{traced} > layout_rem_p0.obj; {patches}"))
    mesh = TriangleMesh(((0, 0, 0), (1, 0, 0), (0, 1, 0)), ((0, 1, 2),))
    layout = Layout(mesh, (), ((1.0, 0.0, 0.0),), (1.0, 1.0, 8.0))

    engine.trace(layout, tmp_path / "work", never)

    sizes = (tmp_path / "work/layout_rem_p0.sizing").read_text().split()
    small, large = (float(size) for size in sizes)
    assert large / small == pytest.approx(2, rel=1e-3)
    # The engine starts from too few quads: triangles of the areas 0.45 and 0.405.
    assert 0.45 / small**2 + 0.405 / large**2 < 0.5 * (0.45 + 0.405)


def test_trace_gives_three_corners_to_a_patch_that_was_left_with_two(scripted_engine, tmp_path):
    # The first corner is there twice, where the border of the patch starts and ends.
    corners = "printf '1\\n3\\n0\\n1\\n0\\n' > layout_rem_p0.corners"
    engine = scripted_engine(steps(trace=f"{TRACED}; {corners}"))
    mesh = TriangleMesh(((0, 0, 0), (1, 0, 0), (0, 1, 0)), ((0, 1, 2),))

    engine.trace(Layout(mesh, (), ((1.0, 0.0, 0.0),)), tmp_path / "work", never)

    assert (tmp_path / "work/layout_rem_p0.corners").read_text().split() == [
        "1",
        "3",
        "0",
        "1",
        "2",
    ]


def test_trace_gives_a_patch_the_mean_size_of_its_area(scripted_engine, tmp_path):
    # Two triangles in one patch, the one with the large quads nine times the area of the other.
    traced = "printf 'v 0 0 0\\nv 1 0 0\\nv 0 1 0\\nv -9 0 0\\nf 1 2 3\\nf 1 3 4\\n'"
    patches = "printf '2\\n0\\n0\\n' > layout_rem_p0.patch; " + CORNERS
    engine = scripted_engine(steps(trace=f"{traced} > layout_rem_p0.obj; {patches}"))
    corners = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (-9.0, 0.0, 0.0))
    mesh = TriangleMesh(corners, ((0, 1, 2), (0, 2, 3)))
    given = []

    for sizes in ((1.0, 1.0, 1.0, 8.0), (1.0, 8.0, 1.0, 1.0)):
        layout = Layout(mesh, (), ((1.0, 0.0, 0.0),) * 2, sizes)
        engine.trace(layout, tmp_path / "work", never)
        given.append(numpy.loadtxt(tmp_path / "work/layout_rem_p0.sizing"))

    # The same for both triangles and, after the total is evened out, for both ways around.
    assert given[0][0] == given[0][1]
    assert given[0] == pytest.approx(given[1])


def test_trace_without_sizes_leaves_none_of_an_earlier_run(scripted_engine, tmp_path):
    engine = scripted_engine(steps(trace=TRACED))
    mesh = TriangleMesh(((0, 0, 0), (1, 0, 0), (0, 1, 0)), ((0, 1, 2),))
    (tmp_path / "layout_rem_p0.sizing").write_text("1\n")

    engine.trace(Layout(mesh, (), ((1.0, 0.0, 0.0),)), tmp_path, never)

    assert not (tmp_path / "layout_rem_p0.sizing").exists()


def test_quadrangulate_ignores_the_result_of_an_earlier_run(scripted_engine, tmp_path):
    engine = scripted_engine(steps(trace=TRACED))
    work = tmp_path / "work"
    work.mkdir()
    (work / RESULT).write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")

    with pytest.raises(QuadEngineError, match="place the quads"):
        quadrangulate(engine, torus(8, 6), 100, work, never)


@pytest.mark.parametrize("error", [None, ZeroDivisionError])
def test_quadrangulate_interrupted_stops_the_program(scripted_engine, tmp_path, error):
    engine = scripted_engine("echo $$ > pid.new; mv pid.new pid; sleep 30")
    pid = tmp_path / "work" / "pid"

    def interrupt() -> bool:
        if pid.exists() and error:
            raise error
        return pid.exists()

    with pytest.raises(error or QuadEngineCancelled):
        quadrangulate(engine, torus(8, 6), 100, tmp_path / "work", interrupt)

    assert pid_gone(int(pid.read_text()))


def test_quadrangulate_program_that_cannot_start_raises(scripted_engine, tmp_path):
    engine = scripted_engine("exit 0")
    program = programs_folder(tmp_path / "files") / "quadwild"
    program.write_bytes(b"\x7fELF not a program")

    with pytest.raises(QuadEngineError, match="could not start"):
        quadrangulate(engine, torus(8, 6), 100, tmp_path / "work", never)


def test_quadrangulate_restores_the_permission_lost_in_the_zip(scripted_engine, tmp_path):
    engine = scripted_engine("echo it ran; exit 3", executable=False)

    with pytest.raises(QuadEngineError, match="it ran"):
        quadrangulate(engine, torus(8, 6), 100, tmp_path / "work", never)


def test_quadrangulate_without_programs_says_so(tmp_path):
    with pytest.raises(QuadEngineError, match="not part of this build"):
        quadrangulate(QuadEngine(tmp_path), torus(8, 6), 100, tmp_path / "work", never)
