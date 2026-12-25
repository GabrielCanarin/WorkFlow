import collections
import math

import numpy
import pytest
from quad_doubles import (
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
from surface_shapes import flat
from test_engine import pid_gone

from wf_create.core.quads import Layout, TriangleMesh
from wf_create.runtime.programs import ProgramCancelled, ProgramError
from wf_create.runtime.quad_engine import QuadEngine, programs_folder
from wf_create.services.surface_gaps import border_loops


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

    with pytest.raises(ProgramError, match="broken mesh"):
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

    with pytest.raises(ProgramError, match=message):
        quadrangulate(engine, torus(8, 6), 100, tmp_path / "work", never)


def test_rebuild_does_not_ask_for_the_flow_the_plugin_draws(scripted_engine, tmp_path):
    engine = scripted_engine(steps(rebuild=f"{TRIANGLE} > mesh_rem.obj"))

    engine.rebuild(torus(8, 6), 1_000, tmp_path / "work", never)

    assert "compute_field 0\n" in (tmp_path / "work/rebuild.txt").read_text()


def test_trace_gives_the_engine_the_lines_and_directions_of_the_layout(scripted_engine, tmp_path):
    engine = scripted_engine(steps(trace=TRACED))
    mesh = TriangleMesh(((0, 0, 0), (1, 0, 0), (0, 1, 0)), ((0, 1, 2),))

    engine.trace(Layout(mesh, ((1, 0, 2),), ((0.6, 0.8, 0.0),)), tmp_path / "work", never)

    assert (tmp_path / "work/layout.sharp").read_text() == "1\n1,0,2\n"
    assert (tmp_path / "work/layout.rosy").read_text() == "1\n4\n0.600000 0.800000 0.000000\n"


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


def test_quadrangulate_ignores_the_result_of_an_earlier_run(scripted_engine, tmp_path):
    engine = scripted_engine(steps(trace=TRACED))
    work = tmp_path / "work"
    work.mkdir()
    (work / RESULT).write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")

    with pytest.raises(ProgramError, match="place the quads"):
        quadrangulate(engine, torus(8, 6), 100, work, never)


@pytest.mark.parametrize("error", [None, ZeroDivisionError])
def test_quadrangulate_interrupted_stops_the_program(scripted_engine, tmp_path, error):
    engine = scripted_engine("echo $$ > pid.new; mv pid.new pid; sleep 30")
    pid = tmp_path / "work" / "pid"

    def interrupt() -> bool:
        if pid.exists() and error:
            raise error
        return pid.exists()

    with pytest.raises(error or ProgramCancelled):
        quadrangulate(engine, torus(8, 6), 100, tmp_path / "work", interrupt)

    assert pid_gone(int(pid.read_text()))


def test_quadrangulate_program_that_cannot_start_raises(scripted_engine, tmp_path):
    engine = scripted_engine("exit 0")
    program = programs_folder(tmp_path / "files") / "quadwild"
    program.write_bytes(b"\x7fELF not a program")

    with pytest.raises(ProgramError, match="could not start"):
        quadrangulate(engine, torus(8, 6), 100, tmp_path / "work", never)


def test_quadrangulate_restores_the_permission_lost_in_the_zip(scripted_engine, tmp_path):
    engine = scripted_engine("echo it ran; exit 3", executable=False)

    with pytest.raises(ProgramError, match="it ran"):
        quadrangulate(engine, torus(8, 6), 100, tmp_path / "work", never)


def test_quadrangulate_without_programs_says_so(tmp_path):
    with pytest.raises(ProgramError, match="not part of this build"):
        quadrangulate(QuadEngine(tmp_path), torus(8, 6), 100, tmp_path / "work", never)


@needs_engine
def test_place_lays_as_many_quads_along_the_border_as_it_is_told(tmp_path):
    # A flat square with nine edges on each side, and ten quads where three would do.
    points, triangles = flat(9, 9)
    mesh = TriangleMesh(tuple(map(tuple, points.tolist())), tuple(map(tuple, triangles.tolist())))
    engine = QuadEngine(ENGINE_FILES)
    layout = Layout(mesh, (), ((1.0, 0.0, 0.0),) * len(triangles))
    traced = engine.trace(layout, tmp_path, never)
    places = numpy.array(traced.vertices)
    border = numpy.zeros((len(places), 2))
    (outline,) = border_loops(numpy.array(traced.triangles))
    border[outline[::-1], 0] = numpy.arange(36) * 40 / 36
    border[outline, 1] = 40
    # The corners of the square are where a quad starts.
    start = outline[::-1].index(int(numpy.abs(places).sum(axis=1).argmin()))
    border[outline, 0] = (border[outline, 0] - border[outline[::-1][start], 0]) % 40

    placed = engine.place(traced, 9, tmp_path, never, tuple(map(tuple, border.tolist())))

    (around,) = border_loops(numpy.array(placed.faces))
    assert len(around) == 40
    assert not (tmp_path / "border.txt").read_text().count("nan")


def test_corners_are_those_of_the_patches_and_where_two_of_them_meet(scripted_engine, tmp_path):
    square = "printf 'v 0 0 0\\nv 1 0 0\\nv 1 1 0\\nv 0 1 0\\nf 1 2 3\\nf 1 3 4\\n'"
    patches = "printf '2\\n0\\n1\\n' > layout_rem_p0.patch"
    corners = "printf '2\\n3\\n0\\n1\\n2\\n3\\n0\\n2\\n2\\n' > layout_rem_p0.corners"
    engine = scripted_engine(steps(trace=f"{square} > layout_rem_p0.obj; {patches}; {corners}"))
    mesh = TriangleMesh(((0, 0, 0), (1, 0, 0), (0, 1, 0)), ((0, 1, 2),))
    traced = engine.trace(Layout(mesh, (), ((1.0, 0.0, 0.0),)), tmp_path / "work", never)

    corners = engine.corners(traced, tmp_path / "work")

    assert set(corners) >= {0, 1, 2}
