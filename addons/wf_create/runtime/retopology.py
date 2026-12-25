# One retopology from start to finish on the worker thread: a background Blender cleans the mesh,
# the engine rebuilds it, a background Blender designs the flow the quads follow, the engine fills
# it with quads and a background Blender takes out the ones the shape does not need.
import math
import shutil
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Self

import numpy

from ..core.mirror import Plane, part_quads
from ..core.quads import Layout, TriangleMesh, border_length, dense_quads
from .files import Cancelled
from .heat import Heat, Strokes, run_worker, save_heat
from .jobs import Report
from .quad_engine import QuadEngine, QuadEngineCancelled, QuadEngineError

# The part of the bar each step takes.
_STEPS = {
    "Cleaning the mesh": (0.0, 0.25),
    "Preparing the surface": (0.25, 0.4),
    "Designing the flow": (0.4, 0.65),
    "Tracing the flow": (0.65, 0.85),
    "Placing the quads": (0.85, 0.95),
    "Laying the quads on the surface": (0.95, 1.0),
}
# How fast the bar moves inside a step whose program does not say how far it is.
_STEP_SECONDS = 25.0
# How much the border may grow when the flow is traced, and how often it is traced again.
_SAME_BORDER, _TRACED_AGAIN = 1e-3, 2


@dataclass(frozen=True)
class Prepared:
    # The mesh without its tears and its small relief, where its points were with the relief, and
    # what the engine made of it before it knew the sizes. The next run of the same mesh can start
    # from here.
    points: numpy.ndarray
    triangles: numpy.ndarray
    detailed: numpy.ndarray
    rebuilt: TriangleMesh


@dataclass(frozen=True)
class Quads:
    points: numpy.ndarray
    faces: numpy.ndarray
    prepared: Prepared
    # What was painted on the original, on each point of the quads.
    paint: numpy.ndarray | None = None


@dataclass(frozen=True)
class Drawing:
    # The lines the user drew, one after the other: where each one ends and whether it closes.
    points: numpy.ndarray
    ends: numpy.ndarray
    closed: numpy.ndarray

    @classmethod
    def of(cls, lines: Sequence[tuple[numpy.ndarray, bool]]) -> Self | None:
        if not lines:
            return None
        return cls(
            numpy.concatenate([points for points, _ in lines]),
            numpy.cumsum([len(points) for points, _ in lines]),
            numpy.array([closed for _, closed in lines]),
        )


@dataclass(frozen=True)
class Retopology:
    points: numpy.ndarray
    triangles: numpy.ndarray
    # None for as many as the shape needs.
    target_quads: int | None
    # A Blender that runs the script and the arguments that come after.
    blender: tuple[str, ...]
    engine_files: Path
    # A folder of this run alone, deleted at the end.
    work: Path
    planes: tuple[Plane, ...] = ()
    # From 0 to 1: how much the quads change size, and how high a detail stands to count.
    detail: float = 0.0
    relief: float = 0.0
    # Read from the mesh when the quads change size and it is not there yet.
    heat: Heat | None = None
    # From an earlier run of the same mesh and planes, with as many dense quads.
    prepared: Prepared | None = None
    strokes: Strokes | None = None
    drawing: Drawing | None = None
    # From 0 to 1: how many of the bumps to take out of the quads.
    smooth: float = 0.0


class _Progress:
    # The programs run for a long time in silence, so the bar creeps towards the next step.
    def __init__(self, report: Report, cancelled: Cancelled) -> None:
        self._report = report
        self._cancelled = cancelled
        self._message = ""
        self._start = self._end = 0.0
        self._since = 0.0
        self._reached = 0.0

    def enter(self, message: str) -> None:
        self._message = message
        self._start, self._end = _STEPS[message]
        self._since = time.monotonic()
        self._show(self._start)

    def cancelled(self) -> bool:
        share = 1 - math.exp((self._since - time.monotonic()) / _STEP_SECONDS)
        self._show(self._start + share * (self._end - self._start))
        return self._cancelled()

    def stopped(self) -> bool:
        # For what runs beside the step shown on the bar.
        return self._cancelled()

    def _show(self, place: float) -> None:
        # A step that is done again does not take the bar back.
        self._reached = max(self._reached, place)
        self._report(self._reached, self._message)


def retopologize(task: Retopology, report: Report, cancelled: Cancelled) -> Quads:
    progress = _Progress(report, cancelled)
    task.work.mkdir(parents=True)
    try:
        return _retopologize(task, progress)
    finally:
        shutil.rmtree(task.work, ignore_errors=True)


def _retopologize(task: Retopology, progress: _Progress) -> Quads:
    work, engine = task.work, QuadEngine(task.engine_files)
    target = part_quads(dense_quads(task.target_quads), task.planes)
    _write_task(task, progress)
    prepared = _ready(task, engine, target, progress)
    layout = _designed(task, target, progress)
    progress.enter("Tracing the flow")
    traced = _traced(task, engine, layout, progress)
    progress.enter("Placing the quads")
    placed = engine.place(traced, target, work / "engine", progress.cancelled)
    if any(len(face) != 4 for face in placed.faces):
        raise QuadEngineError("The engine left faces that are not quads.")

    progress.enter("Laying the quads on the surface")
    points, quads = numpy.array(placed.vertices), numpy.array(placed.faces)
    numpy.savez(work / "quads.npz", points=points, quads=quads)
    files = ("surface.npz", "clean.npz", "flow.npz", "quads.npz", "fitted.npz")
    _blender(task, ["fit", str(target), *files], progress)
    # A cancel that arrives with the last file still means nothing is added.
    if progress.cancelled():
        raise QuadEngineCancelled("Retopology cancelled.")
    with numpy.load(work / "fitted.npz") as fitted:
        return Quads(fitted["points"], fitted["quads"], prepared, fitted.get("paint"))


def _write_task(task: Retopology, progress: _Progress) -> None:
    work = task.work
    progress.enter("Cleaning the mesh")
    given = {"points": task.points, "triangles": task.triangles, "planes": _planes(task)}
    given["smooth"] = numpy.array(task.smooth)
    if task.strokes is not None:
        given |= {"facing": task.strokes.facing, "paint": task.strokes.paint}
    if task.drawing is not None:
        given |= {
            "line_points": task.drawing.points,
            "line_ends": task.drawing.ends,
            "line_closed": task.drawing.closed,
        }
    numpy.savez(work / "surface.npz", **given)
    if task.heat is not None:
        save_heat(work / "heat.npz", task.heat)


def _planes(task: Retopology) -> numpy.ndarray:
    planes = [(plane.axis, plane.place, plane.side) for plane in task.planes]
    return numpy.array(planes).reshape(-1, 3)


def _ready(task: Retopology, engine: QuadEngine, target: int, progress: _Progress) -> Prepared:
    work, dense = task.work, str(dense_quads(task.target_quads))
    if task.prepared is None:
        _blender(task, ["clean", dense, "surface.npz", "clean.npz"], progress)
    else:
        names = ("points", "triangles", "detailed")
        clean = {name: getattr(task.prepared, name) for name in names}
        numpy.savez(work / "clean.npz", planes=_planes(task), **clean)
    progress.enter("Preparing the surface")
    with ThreadPoolExecutor(1) as beside:
        # The map takes as long as the engine does here, and neither waits for the other.
        heat = beside.submit(_read_heat, task, progress)
        prepared = task.prepared or _rebuilt(task, engine, target, progress)
        heat.result()
    _save_mesh(work / "rebuilt.npz", prepared.rebuilt)
    return prepared


def _rebuilt(task: Retopology, engine: QuadEngine, target: int, progress: _Progress) -> Prepared:
    dense = str(dense_quads(task.target_quads))
    _blender(task, ["prepare", dense, "clean.npz", "prepared.npz"], progress)
    mesh = _triangle_mesh(task.work / "prepared.npz")
    rebuilt = engine.rebuild(mesh, target, task.work / "engine", progress.cancelled)
    with numpy.load(task.work / "clean.npz") as clean:
        return Prepared(clean["points"], clean["triangles"], clean["detailed"], rebuilt)


def _read_heat(task: Retopology, progress: _Progress) -> None:
    if task.detail and task.heat is None:
        # Its own folder, because the step beside it writes to a log too.
        beside = task.work / "heat"
        beside.mkdir()
        arguments = ["heat", "0", "../clean.npz", "../heat.npz"]
        run_worker(task.blender, arguments, beside, progress.stopped)


def _designed(task: Retopology, target: int, progress: _Progress) -> Layout:
    progress.enter("Designing the flow")
    files = ["surface.npz", "clean.npz", "rebuilt.npz", "flow.npz"]
    if task.detail:
        files += ["heat.npz", str(task.detail), str(task.relief)]
    # The worker takes 0 for as many as the shape needs.
    final = part_quads(task.target_quads, task.planes) if task.target_quads else 0
    _blender(task, ["design", str(target), str(final), *files], progress)
    with numpy.load(task.work / "flow.npz") as flow:
        return Layout(
            TriangleMesh(_tuples(flow["points"]), _tuples(flow["triangles"])),
            _tuples(flow["sharp"]),
            _tuples(flow["directions"]),
        )


def _traced(
    task: Retopology, engine: QuadEngine, layout: Layout, progress: _Progress
) -> TriangleMesh:
    # What the engine leaves out of the surface shows as new borders.
    work, border = task.work, border_length(layout.mesh)
    traced = engine.trace(layout, work / "engine", progress.cancelled)
    for _ in range(_TRACED_AGAIN):
        if border_length(traced) < border + _SAME_BORDER:
            break
        _save_mesh(work / "traced.npz", traced)
        _blender(task, ["release", "0", "traced.npz", "flow.npz"], progress)
        with numpy.load(work / "flow.npz") as flow:
            sharp = _tuples(flow["sharp"])
        if len(sharp) == len(layout.sharp):
            break
        layout = replace(layout, sharp=sharp)
        traced = engine.trace(layout, work / "engine", progress.cancelled)
    return traced


def _triangle_mesh(path: Path) -> TriangleMesh:
    with numpy.load(path) as mesh:
        return TriangleMesh(_tuples(mesh["points"]), _tuples(mesh["triangles"]))


def _save_mesh(path: Path, mesh: TriangleMesh) -> None:
    numpy.savez(path, points=numpy.array(mesh.vertices), triangles=numpy.array(mesh.triangles))


def _blender(task: Retopology, arguments: Sequence[str], progress: _Progress) -> None:
    run_worker(task.blender, arguments, task.work, progress.cancelled)


def _tuples(rows: numpy.ndarray) -> tuple[tuple, ...]:
    return tuple(map(tuple, rows.tolist()))
