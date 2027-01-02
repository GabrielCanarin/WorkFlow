# A mesh of many loose pieces worked as a few groups of them side by side, each by a run of its own.
# Every step takes far less time on a part of the quads.
import os
import threading
import time
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from ..runtime.path_run import PathQuads, PathTask, Stage, run_path
from ..runtime.programs import ProgramCancelled
from ..runtime.retopology import Drawing
from .by_hand import ByHand
from .notes import Notes
from .pieces import Pieces
from .quad_mesh import QuadMesh, put_together

# How many groups there are, by the fewest processors that do.
_GROUPS = ((12, 4), (8, 3), (0, 2))
_POLL_SECONDS = 0.05


def groups_at_once() -> int:
    processors = os.cpu_count() or 1
    if processors == 1:
        return 1
    return next(groups for fewest, groups in _GROUPS if processors >= fewest)


def quads_of_groups(
    pieces: Pieces, task: PathTask, count: int, folder: Path, notes: Notes
) -> QuadMesh:
    # task: the whole mesh. A left and a right piece that match are in the same group.
    groups = pieces.groups(groups_at_once())
    notes.add(f"worked as {len(pieces.areas)} pieces in {len(groups)} groups")
    tasks, drawn = [], ByHand.of(task).by_piece(pieces)
    for own, share in groups:
        points, triangles = pieces.only(own)
        asked = max(1, round(count * share)), pieces.middle, task.exact and task.count is not None
        given = dict(zip(("count", "middle", "exact"), asked, strict=True))
        lines = [(part.points, part.closed) for piece, part in drawn if piece in own]
        given["drawing"] = Drawing.of(lines)
        tasks.append(replace(task, points=points, triangles=triangles, **given))
    made = all_run(tasks, folder, notes)
    return put_together([QuadMesh(each.points, each.faces) for each in made])


def all_run(
    tasks: Sequence[PathTask], folder: Path, notes: Notes, at_once: int | None = None
) -> list[PathQuads]:
    # When one breaks the others are stopped.
    stopped, stages = threading.Event(), [Stage.CLEAN] * len(tasks)

    def run(number: int) -> PathQuads:
        own = folder / f"group{number}"
        own.mkdir()

        def seen(stage: Stage) -> None:
            stages[number] = stage

        try:
            return run_path(tasks[number], own, stopped.is_set, seen)
        except BaseException:
            stopped.set()
            raise

    with ThreadPoolExecutor(at_once or len(tasks)) as pool:
        running = [pool.submit(run, number) for number in range(len(tasks))]
        try:
            _wait(running, stages, notes)
        finally:
            stopped.set()
    failures = [each.exception() for each in running]
    # The ones that were stopped say nothing about the reason.
    for failure in failures:
        if failure is not None and not isinstance(failure, ProgramCancelled):
            raise failure
    made = [each.result() for each in running]
    for number, each in enumerate(made):
        notes.add(f"group {number}:\n{each.notes}")
    return made


def _wait(running: Sequence[Future[PathQuads]], stages: Sequence[Stage], notes: Notes) -> None:
    # What all of them have come to is what the run is doing.
    order, told = list(Stage), 0
    while not all(each.done() for each in running):
        reached = min(map(order.index, stages))
        if reached > told:
            told = reached
            notes.begin(order[told])
        time.sleep(_POLL_SECONDS)
