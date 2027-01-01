import sys
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path

import numpy
import pytest

from wf_create.core.mirror import Plane
from wf_create.reflow.by_hand import ByHand
from wf_create.reflow.guides.drawn import Drawn
from wf_create.reflow.laying import Job, Laying
from wf_create.runtime.heat import Strokes
from wf_create.runtime.path_run import PathTask
from wf_create.runtime.retopology import Quads, Retopology
from wf_create.services.polylines import Line
from wf_create.services.step_files import SIDE_GUIDES, WHOLE_GUIDES, WIDTH_GUIDES, lines_of, loaded

MESH = numpy.eye(3), numpy.array([[0, 1, 2]])
ASKED = 1_000


def known(value) -> Future:
    done: Future = Future()
    done.set_result(value)
    return done


class StandIn:
    # An engine that gives so many quads for each time it is asked.
    def __init__(self, *gives: int) -> None:
        self._gives = list(gives)
        self.asked: list[Retopology] = []
        self.stops = 0

    def start(self, task: Retopology) -> Future[Quads]:
        self.asked.append(task)
        faces = numpy.zeros((self._gives.pop(0), 4), dtype=numpy.int32)
        return known(Quads(numpy.eye(4, 3, dtype=numpy.float32), faces, None))

    def stop(self) -> None:
        self.stops += 1


def line(x: float) -> Line:
    return Line(numpy.array([(x, 0.0, 0.0), (x, 1.0, 0.0)]))


GUIDES = Drawn(lines=[line(1)], field=[line(2)], shared_field=[line(3), line(4)])


def job(**more) -> Job:
    files = [known(Path("shape") / f"{name}.npz") for name in ("clean", "corners", "twin")]
    return Job(MESH, *files, rich=True, count=ASKED, asked=ASKED, **more)


def laying(engine: StandIn, folder: Path, **more) -> Laying:
    given = {"count": ASKED, "detail": 0.6, "relief": 0.5} | more
    task = PathTask(*MESH, blender=(sys.executable,), engine_files=folder, **given)
    return Laying(engine, task, folder)


def test_laying_goes_on_with_the_run_that_waits_for_the_guides(tmp_path):
    engine, work = StandIn(900), job()
    laid = laying(engine, tmp_path)

    laid.begin(work, ASKED)
    assert not engine.asked[0].shape.guides.done()
    mesh = laid.laid(work, ASKED, GUIDES)

    assert len(engine.asked) == 1
    assert len(mesh.quads) == 900
    assert mesh.points.dtype == numpy.float64
    guides = loaded(str(engine.asked[0].shape.guides.result()))
    places = {
        name: [each.points[0, 0] for each in lines_of(guides, name)]
        for name in (WIDTH_GUIDES, SIDE_GUIDES, WHOLE_GUIDES)
    }
    assert places == {WIDTH_GUIDES: [1], SIDE_GUIDES: [3, 4], WHOLE_GUIDES: [2]}


@pytest.mark.parametrize("change", ["another count", "another shape", "stopped", "used"])
def test_laying_starts_again_when_no_run_waits_for_it(tmp_path, change):
    engine, work = StandIn(900, 950, 980), job()
    laid = laying(engine, tmp_path)
    laid.begin(work, ASKED)
    asked = ASKED + 15 if change == "another count" else ASKED
    if change == "another shape":
        work = job()
    if change == "stopped":
        laid.stop()
    if change == "used":
        laid.laid(work, ASKED, GUIDES)

    laid.laid(work, asked, GUIDES)

    assert len(engine.asked) == 2
    assert engine.asked[1].target_quads == asked


def test_laying_asks_for_smaller_forms_where_there_are_quads_to_spare(tmp_path):
    engine = StandIn(900, 900)
    laid = laying(engine, tmp_path)

    laid.laid(job(), ASKED, GUIDES)
    laid.laid(replace(job(), rich=False), ASKED, GUIDES)

    assert [each.detail for each in engine.asked] == pytest.approx([0.6, 0.8])
    assert [each.relief for each in engine.asked] == [0.5, 0.5]


def test_laying_makes_one_side_of_a_mirror_and_both_of_loose_pieces(tmp_path):
    engine, plane = StandIn(900, 900), Plane(0, 0.0)
    laid = laying(engine, tmp_path)

    laid.laid(job(plane=plane), ASKED, GUIDES)
    laid.laid(job(apart=True), ASKED, GUIDES)

    assert [each.planes for each in engine.asked] == [(plane,), ()]
    assert engine.asked[0].shape.twin is not None
    assert engine.asked[1].shape.twin is None


def test_laying_pieces_leaves_room_for_the_quads_their_strips_add(tmp_path):
    engine = StandIn(1_040)

    laying(engine, tmp_path).laid(job(apart=True), ASKED, GUIDES)

    (asked,) = engine.asked
    assert asked.target_quads == pytest.approx(ASKED / 1.15, abs=1)


def test_laying_pieces_with_far_too_many_quads_asks_for_fewer(tmp_path):
    engine = StandIn(1_250, 1_040)

    mesh = laying(engine, tmp_path).laid(job(apart=True), ASKED, GUIDES)

    first, second = (each.target_quads for each in engine.asked)
    assert second == pytest.approx(first * ASKED / 1_250, abs=1)
    assert len(mesh.quads) == 1_040


def test_laying_strips_that_cannot_do_with_fewer_quads_asks_once(tmp_path):
    engine = StandIn(1_900)

    mesh = laying(engine, tmp_path).laid(job(apart=True), ASKED, GUIDES)

    assert len(engine.asked) == 1
    assert len(mesh.quads) == 1_900


def test_laying_a_part_nobody_asked_a_number_for_asks_for_fewer_too(tmp_path):
    engine = StandIn(1_250, 1_040)

    part = {"middle": 0.0, "exact": False}
    mesh = laying(engine, tmp_path, **part).laid(job(apart=True), ASKED, GUIDES)

    assert len(mesh.quads) == 1_040


def test_laying_pieces_keeps_the_count_that_is_nearer(tmp_path):
    engine = StandIn(1_250, 700)

    mesh = laying(engine, tmp_path).laid(job(apart=True), ASKED, GUIDES)

    assert len(mesh.quads) == 1_250


@pytest.mark.parametrize(
    ("more", "apart"),
    [
        ({"count": None}, True),
        ({}, False),
    ],
    ids=["nobody asked", "one skin"],
)
def test_laying_lets_some_more_quads_pass(tmp_path, more, apart):
    engine = StandIn(1_150)

    laying(engine, tmp_path, **more).laid(job(apart=apart), ASKED, GUIDES)

    assert len(engine.asked) == 1


def test_laying_tells_the_engine_what_the_user_painted(tmp_path):
    engine, strokes = StandIn(900, 900), Strokes(numpy.eye(3), numpy.ones((3, 2)), numpy.eye(3))
    laid = laying(engine, tmp_path)

    laid.laid(job(), ASKED, GUIDES)
    laid.laid(job(by_hand=ByHand([line(5)], strokes)), ASKED, GUIDES)

    plain, drawn = engine.asked
    assert plain.strokes is None
    assert drawn.strokes is strokes
    # The guides hold the lines. Given them too it would make rings of its own of the circles.
    assert drawn.drawing is None
