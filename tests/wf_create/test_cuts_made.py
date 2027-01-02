import sys
from dataclasses import replace
from pathlib import Path

import numpy
import pytest
from quad_doubles import ENGINE_FILES, needs_engine
from reflow_shapes import straight
from reflow_tubes import COLUMNS, RADIUS, open_tube, ring_at
from surface_shapes import cylinder, finer

from wf_create.core.mirror import Plane
from wf_create.reflow.cuts import made
from wf_create.reflow.cuts.bands import Band
from wf_create.reflow.cuts.fitted import fitted
from wf_create.reflow.cuts.made import quads_in_parts
from wf_create.reflow.notes import Notes
from wf_create.reflow.path import run
from wf_create.reflow.quad_mesh import QuadMesh, edge_uses
from wf_create.runtime.path_run import PathQuads, PathTask
from wf_create.runtime.retopology import Cuts, Drawing
from wf_create.services.polylines import Line, point_tree, reflected
from wf_create.services.surface_gaps import border_loops
from wf_create.services.surface_topology import halves

pytestmark = pytest.mark.blender

LONG = 24
COUNT = COLUMNS * LONG
MIDDLE = Plane(0, 0.0)


def lying(points: numpy.ndarray) -> numpy.ndarray:
    # A tube along x, its middle in the origin.
    return points[:, [2, 0, 1]] - (LONG / 2, 0, 0)


def ring(along: float) -> Line:
    return Line(lying(ring_at(along + LONG / 2).points), True)


def asked(*cuts: tuple[Line, bool], planes: tuple[Plane, ...] = (), **more) -> PathTask:
    tube = open_tube()
    lines = [(line.points, line.closed, (alone, False, False)) for line, alone in cuts]
    given = {"count": COUNT, "blender": (sys.executable,), "engine_files": Path("engine")}
    given |= {"planes": planes, "cuts": Cuts.of(lines)}
    return PathTask(lying(tube.points), halves(tube.quads), **given | more)


@pytest.fixture
def engine(monkeypatch):
    # Stands in for the engine: a tube of as many quads as asked, as long as what it is given.
    seen = []

    def tubes(tasks, _folder, _notes, _at_once) -> list[PathQuads]:
        seen.extend(tasks)
        found = []
        for task in tasks:
            low, high = task.points.min(axis=0), task.points.max(axis=0)
            tube = open_tube(rows=2 * round(task.count / COLUMNS / 2))
            points = lying(tube.points)
            least, most = points.min(axis=0), points.max(axis=0)
            points = low + (points - least) / (most - least) * (high - low)
            found.append(PathQuads(points, tube.quads, ""))
        return found

    monkeypatch.setattr(made, "all_run", tubes)
    return seen


def parts_of(task: PathTask, folder: Path) -> tuple[QuadMesh, numpy.ndarray]:
    return quads_in_parts(task, folder, Notes(lambda _: None))


def borders(mesh: QuadMesh, part: numpy.ndarray, number: int) -> list[numpy.ndarray]:
    return [mesh.points[loop] for loop in border_loops(mesh.quads[part == number])]


def test_quads_in_parts_of_a_cut_tube_are_two_that_meet(engine, tmp_path):
    mesh, part = parts_of(asked((ring(3.4), False)), tmp_path)

    sizes = numpy.bincount(part)
    assert len(sizes) == 2
    assert sizes[0] > sizes[1]
    large, small = (
        min(borders(mesh, part, number), key=lambda loop: abs(loop[:, 0].mean() - 3.4))
        for number in (0, 1)
    )
    assert len(large) == len(small)
    assert point_tree(large).nearest(small)[1].max() == 0


def test_quads_in_parts_shares_the_quads_and_tells_the_engine_what_it_is(engine, tmp_path):
    parts_of(asked((ring(3.4), False), detail=0.75), tmp_path)

    large, small = engine
    assert large.count + small.count == COUNT
    assert large.count / small.count == pytest.approx((12 + 3.4) / (12 - 3.4), rel=0.05)
    for task in engine:
        assert task.cut_out
        assert task.cuts is None
        assert len(task.heat.levels) == len(task.heat.points)


def test_quads_in_parts_with_a_mirror_makes_one_side_and_reflects_it(engine, tmp_path):
    mesh, part = parts_of(asked((ring(6.3), False), planes=(MIDDLE,)), tmp_path)

    assert len(engine) == 2
    assert [task.planes for task in engine].count(()) == 1
    assert len(numpy.bincount(part)) == 3
    away = point_tree(mesh.points).nearest(reflected(mesh.points, MIDDLE))[1]
    assert away.max() < 1e-6


def test_quads_in_parts_of_a_cut_on_one_side_alone_are_whole_on_the_other(engine, tmp_path):
    mesh, part = parts_of(asked((ring(6.3), True), planes=(MIDDLE,)), tmp_path)

    assert len(numpy.bincount(part)) == 2
    (one, other) = borders(mesh, part, 0)
    assert sorted((one[:, 0].mean(), other[:, 0].mean())) == pytest.approx([-12, 6.3], abs=0.1)


def test_quads_in_parts_of_a_cut_along_the_mirror_are_two_halves_alike(engine, tmp_path):
    mesh, part = parts_of(asked((ring(0.02), False), planes=(MIDDLE,)), tmp_path)

    (whole,) = engine
    assert whole.planes == (MIDDLE,)
    assert numpy.bincount(part).tolist() == [len(mesh.quads) / 2] * 2
    for number in (0, 1):
        middle = min(borders(mesh, part, number), key=lambda loop: abs(loop[:, 0].mean()))
        assert middle[:, 0] == pytest.approx(0, abs=1e-6)


def test_quads_in_parts_closes_the_small_holes_of_the_mesh_before_the_cut(
    engine, tmp_path, few_dense_quads
):
    task = asked((ring(3.4), False))
    torn = replace(task, triangles=numpy.delete(task.triangles, len(task.triangles) // 4, axis=0))

    parts_of(torn, tmp_path)

    assert [len(border_loops(part.triangles)) for part in engine] == [2, 2]


def test_quads_in_parts_cuts_a_mesh_in_shreds_where_it_is_mended(engine, tmp_path, monkeypatch):
    task, notes = asked((ring(3.4), False)), Notes(lambda _: None)
    monkeypatch.setattr(made, "mended", lambda points, triangles, *_: finer(points, triangles))

    quads_in_parts(task, tmp_path, notes)

    assert len(engine) == 2
    assert sum(len(part.triangles) for part in engine) > 3 * len(task.triangles)
    assert "mended" in notes.text


def test_quads_in_parts_of_a_cut_beside_the_mesh_are_nothing(engine, tmp_path):
    notes = Notes(lambda _: None)

    assert quads_in_parts(asked((ring(30), False)), tmp_path, notes) is None
    assert not engine
    assert "no cut goes through" in notes.text


def test_quads_in_parts_lays_a_narrow_strip_without_the_engine(engine, tmp_path):
    mesh, part = parts_of(asked((ring(3), False), (ring(5), False)), tmp_path)

    assert len(engine) == 2
    strip = numpy.bincount(part).argmin()
    assert [len(loop) for loop in borders(mesh, part, strip)] == [COLUMNS, COLUMNS]
    assert (edge_uses(mesh.quads)[1] <= 2).all()


def test_quads_in_parts_asks_the_engine_for_a_strip_that_was_not_filled(
    engine, tmp_path, monkeypatch
):
    def not_filled(parts, walls, seams) -> list[QuadMesh | None]:
        return [
            None if isinstance(part, Band) else mesh
            for part, mesh in zip(parts, fitted(parts, walls, seams), strict=True)
        ]

    monkeypatch.setattr(made, "fitted", not_filled)

    mesh, part = parts_of(asked((ring(3), False), (ring(5), False)), tmp_path)

    assert len(engine) == 3
    assert len(numpy.bincount(part)) == 3
    assert (edge_uses(mesh.quads)[1] <= 2).all()


def test_quads_in_parts_lays_a_thin_bar_without_the_engine(engine, tmp_path):
    # Eight of these quads go around the tube, and the bar is six of them long.
    task = asked((ring(-6), False), (ring(6), False), count=COUNT // 4)

    mesh, part = parts_of(task, tmp_path)

    assert len(engine) == 2
    assert 8 * 6 <= numpy.bincount(part).max() < 8 * 6 * 1.25
    assert (edge_uses(mesh.quads)[1] <= 2).all()


def test_quads_in_parts_leaves_a_bar_with_lines_on_it_to_the_engine(engine, tmp_path):
    line = straight((-3, 0, RADIUS), (3, 0, RADIUS))
    drawn = Drawing.of([(line.points, False)])
    cuts = (ring(-6), False), (ring(6), False)

    parts_of(asked(*cuts, count=COUNT // 4, drawing=drawn), tmp_path)

    assert len(engine) == 3


def test_quads_in_parts_gives_each_part_the_lines_drawn_on_it(engine, tmp_path):
    line = straight((-8, 0, RADIUS), (8, 0, RADIUS))
    task = asked((ring(3.4), False), drawing=Drawing.of([(line.points, False)]))

    parts_of(task, tmp_path)

    for each in engine:
        drawn, own = each.drawing.points[:, 0], each.points[:, 0]
        assert own.min() - 0.01 < drawn.min() < drawn.max() < own.max() + 0.01


def one_by_one(tasks, folder: Path, _notes, _at_once) -> list[PathQuads]:
    # In this same program, where the shapes are fine with a few dense quads.
    found = []
    for number, task in enumerate(tasks):
        own = folder / str(number)
        own.mkdir()
        task.save(own)
        run(own)
        found.append(PathQuads.load(own))
    return found


@needs_engine
def test_run_of_a_cut_post_gives_quads_by_part(tmp_path, monkeypatch, few_dense_quads):
    monkeypatch.setattr(made, "all_run", one_by_one)
    post = cylinder()
    cut = ring_at(2.03, 1.0)
    cuts = Cuts.of([(cut.points, True, (False, False, False))])
    PathTask(post.points, post.triangles, 400, (sys.executable,), ENGINE_FILES, cuts=cuts).save(
        tmp_path
    )

    run(tmp_path)

    found = PathQuads.load(tmp_path)
    assert len(numpy.bincount(found.parts)) == 2
    assert 320 < len(found.faces) < 480
    mesh = QuadMesh(found.points, found.faces)
    ends = [
        min(borders(mesh, found.parts, number), key=lambda loop: abs(loop[:, 2].mean() - 2.03))
        for number in (0, 1)
    ]
    assert len(ends[0]) == len(ends[1])
    assert point_tree(ends[0]).nearest(ends[1])[1].max() < 1e-6
