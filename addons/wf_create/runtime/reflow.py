# The retopology of a mesh: a Blender of its own runs the whole path of the reflow folder, which
# leads the rows along the lines the user drew and those it finds in the shape. Where the path does
# not go, or breaks, the engine alone makes the quads.
import contextlib
import shutil
import traceback
from pathlib import Path

from .files import Cancelled
from .jobs import Report
from .machine import nearest_existing
from .path_run import PathTask, Stage, run_path
from .programs import ProgramCancelled, ProgramError
from .progress import Progress
from .retopology import Quads, Retopology, retopologize

_MESSAGES = {
    Stage.CLEAN: "Cleaning the mesh",
    Stage.LINES: "Finding the lines of the shape",
    Stage.QUADS: "Placing the quads",
    Stage.ROWS: "Straightening the rows",
    Stage.CHECK: "Checking the result",
}
_UNCUT = "The parts could not be made. Move the cuts a little and try again."
# A mesh of a million triangles writes less than half of this.
_ROOM = 1024**3
# Where on the bar each stage ends.
_ENDS = {
    Stage.CLEAN: 0.25,
    Stage.LINES: 0.4,
    Stage.QUADS: 0.6,
    Stage.ROWS: 0.95,
    Stage.CHECK: 1.0,
}


def retopologize_best(task: Retopology, report: Report, cancelled: Cancelled) -> Quads:
    # What a program says when the disk fills up in the middle explains nothing.
    if shutil.disk_usage(nearest_existing(task.work)).free < _ROOM:
        raise ProgramError("The disk is almost full. Free 1 GB of it and try again.")
    if can_reflow(task):
        try:
            return _reflow(task, report, cancelled)
        except ProgramCancelled:
            raise
        except Exception as error:
            # Whatever broke there, the engine alone does not need it.
            traceback.print_exc()
            _keep(task.work, str(error))
            if task.cuts is not None:
                # It would give the mesh back whole.
                raise ProgramError(_UNCUT) from error
    return retopologize(task, report, cancelled)


def can_reflow(task: Retopology) -> bool:
    # The path makes only two sides alike: of more mirrors it would keep the first one.
    return len(task.planes) <= 1


def _reflow(task: Retopology, report: Report, cancelled: Cancelled) -> Quads:
    progress = Progress(report, cancelled, _steps())
    progress.enter(_MESSAGES[Stage.CLEAN])
    asked = PathTask(
        task.points,
        task.triangles,
        task.target_quads,
        task.blender,
        task.engine_files,
        task.planes,
        task.detail,
        task.relief,
        smooth=task.smooth,
        strokes=task.strokes,
        drawing=task.drawing,
        cuts=task.cuts,
    )
    # Not the folder of the engine alone: Windows may hold on to it after a run that broke.
    folder = task.work.with_name(f"{task.work.name}-path")
    folder.mkdir(parents=True)
    try:
        made = run_path(
            asked,
            folder,
            progress.cancelled,
            lambda stage: progress.enter(_MESSAGES[stage]),
        )
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    _keep(task.work, made.notes)
    return Quads(made.points, made.faces, None, made.paint, made.parts)


def _steps() -> dict[str, tuple[float, float]]:
    starts = [0.0, *_ENDS.values()]
    return {
        _MESSAGES[stage]: (start, end)
        for start, (stage, end) in zip(starts, _ENDS.items(), strict=False)
    }


def _keep(work: Path, notes: str) -> None:
    # The user gets quads all the same, so what went wrong stays beside the folders of the runs.
    with contextlib.suppress(OSError):
        work.with_name("reflow-last.txt").write_text(notes, encoding="utf-8")
