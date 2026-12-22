# One retopology from start to finish on the worker thread: a background Blender thins the mesh,
# the engine turns it into quads and a background Blender lays them on the original.
import math
import shutil
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy

from ..core.quads import TriangleMesh, input_triangles
from .files import Cancelled
from .jobs import Report
from .quad_engine import QuadEngine, QuadEngineCancelled, QuadEngineError, run_step

_WORKER = Path(__file__).resolve().parents[1] / "geometry_worker.py"
_ENGINE_START, _ENGINE_END = 0.08, 0.95
# How fast the bar moves inside a step whose program does not say how far it is.
_STEP_SECONDS = 25.0


@dataclass(frozen=True)
class Quads:
    points: numpy.ndarray
    faces: numpy.ndarray


@dataclass(frozen=True)
class Retopology:
    points: numpy.ndarray
    triangles: numpy.ndarray
    target_quads: int
    # A Blender that runs the script and the arguments that come after.
    blender: tuple[str, ...]
    engine_files: Path
    # A folder of this run alone, deleted at the end.
    work: Path


class _Progress:
    # The programs run for a long time in silence, so the bar creeps towards the next step.
    def __init__(self, report: Report, cancelled: Cancelled) -> None:
        self._report = report
        self._cancelled = cancelled
        self._message = ""
        self._start = self._end = 0.0
        self._since = 0.0

    def enter(self, start: float, end: float, message: str) -> None:
        self._start, self._end, self._message = start, end, message
        self._since = time.monotonic()
        self._report(start, message)

    def engine_step(self, progress: float, message: str) -> None:
        span = _ENGINE_END - _ENGINE_START
        following = min((step for step in (0.5, 0.9, 1.0) if step > progress), default=1.0)
        self.enter(_ENGINE_START + progress * span, _ENGINE_START + following * span, message)

    def cancelled(self) -> bool:
        share = 1 - math.exp((self._since - time.monotonic()) / _STEP_SECONDS)
        self._report(self._start + share * (self._end - self._start), self._message)
        return self._cancelled()


def retopologize(task: Retopology, report: Report, cancelled: Cancelled) -> Quads:
    progress = _Progress(report, cancelled)
    task.work.mkdir(parents=True)
    try:
        return _retopologize(task, progress)
    finally:
        shutil.rmtree(task.work, ignore_errors=True)


def _retopologize(task: Retopology, progress: _Progress) -> Quads:
    work = task.work
    progress.enter(0.0, _ENGINE_START, "Reading the mesh")
    numpy.savez(work / "surface.npz", points=task.points, triangles=task.triangles)
    limit = str(input_triangles(task.target_quads))
    _blender(task, ["prepare", "surface.npz", limit, "prepared.npz"], progress)
    with numpy.load(work / "prepared.npz") as prepared:
        mesh = TriangleMesh(_tuples(prepared["points"]), _tuples(prepared["triangles"]))

    placed = QuadEngine(task.engine_files).quadrangulate(
        mesh, task.target_quads, work / "engine", progress.engine_step, progress.cancelled
    )
    if any(len(face) != 4 for face in placed.faces):
        raise QuadEngineError("The engine left faces that are not quads.")

    progress.enter(_ENGINE_END, 1.0, "Laying the quads on the surface")
    faces = numpy.array(placed.faces)
    numpy.savez(work / "quads.npz", points=numpy.array(placed.vertices), quads=faces)
    _blender(task, ["fit", "surface.npz", "quads.npz", "fitted.npy"], progress)
    # A cancel that arrives with the last file still means nothing is added.
    if progress.cancelled():
        raise QuadEngineCancelled("Retopology cancelled.")
    return Quads(numpy.load(work / "fitted.npy"), faces)


def _blender(task: Retopology, arguments: Sequence[str], progress: _Progress) -> None:
    run_step([*task.blender, str(_WORKER), "--", *arguments], task.work, progress.cancelled)


def _tuples(rows: numpy.ndarray) -> tuple[tuple, ...]:
    return tuple(map(tuple, rows.tolist()))
