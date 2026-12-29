import sys
import threading
import time
from pathlib import Path

import numpy
import pytest
from surface_shapes import flat

from wf_create.reflow import groups
from wf_create.reflow.groups import groups_at_once, quads_of_groups
from wf_create.reflow.notes import Notes
from wf_create.reflow.pieces import Pieces
from wf_create.runtime.path_run import PathQuads, PathTask, Stage
from wf_create.runtime.programs import ProgramCancelled, ProgramError

SIDE = 10


@pytest.fixture(autouse=True)
def two_groups(monkeypatch):
    monkeypatch.setattr(groups, "groups_at_once", lambda: 2)


def task(**more) -> PathTask:
    # Three sheets above each other, one of them twice as large.
    points, triangles = flat(SIDE, SIDE)
    sheets = [points, numpy.add(points, (0, 0, 5)), points * (2, 1, 1) + (0, 0, 9)]
    numbers = [triangles + index * len(points) for index in range(3)]
    given = {"count": 400, "blender": (sys.executable,), "engine_files": Path("engine")}
    return PathTask(numpy.concatenate(sheets), numpy.concatenate(numbers), **given | more)


def quads_of(asked: PathTask, folder: Path, notes: Notes | None = None):
    pieces = Pieces(asked.points, asked.triangles, 400, None)
    return quads_of_groups(pieces, asked, 400, folder, notes or Notes(lambda _: None))


def one_quad(asked: PathTask) -> PathQuads:
    return PathQuads(asked.points[:4], numpy.array([[0, 1, 2, 3]]), f"{asked.count} quads")


@pytest.mark.parametrize(("processors", "expected"), [(1, 1), (4, 2), (8, 3), (12, 4), (32, 4)])
def test_groups_at_once_grow_with_the_processors(monkeypatch, processors, expected):
    monkeypatch.setattr(groups.os, "cpu_count", lambda: processors)

    assert groups_at_once() == expected


def test_quads_of_groups_are_those_of_all_of_them(tmp_path, monkeypatch):
    tasks = []

    def run(asked, folder, _cancelled, _seen):
        assert folder.is_dir()
        tasks.append(asked)
        return one_quad(asked)

    monkeypatch.setattr(groups, "run_path", run)
    asked, notes = task(detail=0.75), Notes(lambda _: None)

    mesh = quads_of(asked, tmp_path, notes)

    assert mesh.quads.tolist() == [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert len(mesh.points) == 8
    assert sorted(each.count for each in tasks) == [200, 200]
    assert all(each.middle == SIDE and each.detail == 0.75 and each.exact for each in tasks)
    assert sum(len(each.triangles) for each in tasks) == len(asked.triangles)
    assert "200 quads" in notes.text


def test_quads_of_groups_ask_for_one_quad_at_least(tmp_path, monkeypatch):
    # None at all would be read as as many as the shape needs.
    tasks = []
    monkeypatch.setattr(
        groups, "run_path", lambda asked, *_: tasks.append(asked) or one_quad(asked)
    )
    asked = task()
    points = asked.points * numpy.where(numpy.arange(len(asked.points)) < 121, 0.01, 1)[:, None]
    pieces = Pieces(points, asked.triangles, 400, None)

    quads_of_groups(pieces, asked, 1, tmp_path, Notes(lambda _: None))

    assert min(each.count for each in tasks) == 1


def test_quads_of_groups_nobody_asked_a_number_for_are_free(tmp_path, monkeypatch):
    tasks = []
    monkeypatch.setattr(
        groups, "run_path", lambda asked, *_: tasks.append(asked) or one_quad(asked)
    )

    quads_of(task(count=None), tmp_path)

    assert [each.exact for each in tasks] == [False, False]


def test_quads_of_groups_tell_a_stage_once_all_have_come_to_it(tmp_path, monkeypatch):
    first = threading.Event()

    def run(asked, folder, _cancelled, seen):
        seen(Stage.QUADS)
        if folder.name == "group0":
            first.wait(5)
        seen(Stage.ROWS)
        time.sleep(0.2)
        return one_quad(asked)

    monkeypatch.setattr(groups, "run_path", run)
    told = []

    def heard(stage: Stage) -> None:
        told.append(stage)
        first.set()

    quads_of(task(), tmp_path, Notes(heard))

    assert told == [Stage.QUADS, Stage.ROWS]


@pytest.mark.parametrize("broken", ["group0", "group1"])
def test_quads_of_groups_when_one_breaks_stop_the_others(tmp_path, monkeypatch, broken):
    def run(_asked, folder, cancelled, _seen):
        if folder.name == broken:
            raise ProgramError("no quads")
        deadline = time.monotonic() + 5
        while not cancelled() and time.monotonic() < deadline:
            time.sleep(0.01)
        raise ProgramCancelled("Cancelled." if cancelled() else "nobody asked")

    monkeypatch.setattr(groups, "run_path", run)

    with pytest.raises(ProgramError, match="no quads"):
        quads_of(task(), tmp_path)
