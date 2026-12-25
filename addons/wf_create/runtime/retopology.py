# One retopology from start to finish on the worker thread: a background Blender cleans the mesh,
# the engine rebuilds it, Blender designs the flow the quads follow, the engine fills it with quads
# and Blender takes out the ones the shape does not need.
import math
import shutil
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Self

import numpy

from ..core.mirror import Plane, part_quads
from ..core.quads import Layout, QuadMesh, TriangleMesh, border_length, dense_quads
from .files import Cancelled
from .heat import Heat, Strokes, save_heat
from .jobs import Report
from .programs import GeometryWorker, ProgramCancelled, ProgramError
from .quad_engine import QuadEngine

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
    # Opened first, the Blenders are ready by the time the mesh is.
    reads_map = bool(task.detail) and task.heat is None
    heat = GeometryWorker(task.blender, task.work, "heat") if reads_map else nullcontext()
    try:
        with GeometryWorker(task.blender, task.work) as worker, heat as heat_worker:
            return _Run(task, progress, worker, heat_worker).quads()
    finally:
        shutil.rmtree(task.work, ignore_errors=True)


class _Run:
    def __init__(
        self,
        task: Retopology,
        progress: _Progress,
        worker: GeometryWorker,
        heat_worker: GeometryWorker | None,
    ) -> None:
        self._task = task
        self._progress = progress
        self._worker = worker
        # None when the map is known or not wanted.
        self._heat_worker = heat_worker
        # Tells the map that nobody waits for it any more.
        self._failed = threading.Event()
        self._engine = QuadEngine(task.engine_files)
        self._engine_work = task.work / "engine"
        # Of the whole mesh, and of the part beside the mirrors.
        self._dense = dense_quads(task.target_quads)
        self._part = part_quads(self._dense, task.planes)

    def quads(self) -> Quads:
        self._progress.enter("Cleaning the mesh")
        self._write_task()
        prepared = self._prepared()
        layout = self._designed()
        self._progress.enter("Tracing the flow")
        traced = self._traced(layout)
        self._progress.enter("Placing the quads")
        placed = self._engine.place(traced, self._part, self._engine_work, self._progress.cancelled)
        if any(len(face) != 4 for face in placed.faces):
            raise ProgramError("The engine left faces that are not quads.")
        return self._laid(placed, prepared)

    def _step(self, name: str, quads: int, *arguments: str) -> None:
        self._worker.run([name, str(quads), *arguments], self._progress.cancelled)

    def _write_task(self) -> None:
        task = self._task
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
        numpy.savez(task.work / "surface.npz", **given)
        if task.heat is not None:
            save_heat(task.work / "heat.npz", task.heat)

    def _prepared(self) -> Prepared:
        task = self._task
        if task.prepared is None:
            self._step("clean", self._dense, "surface.npz", "clean.npz")
        else:
            names = ("points", "triangles", "detailed")
            clean = {name: getattr(task.prepared, name) for name in names}
            numpy.savez(task.work / "clean.npz", planes=_planes(task), **clean)
        self._progress.enter("Preparing the surface")
        with ThreadPoolExecutor(1) as beside:
            # The map takes as long as the engine does here, and neither waits for the other.
            heat = beside.submit(self._read_heat)
            try:
                prepared = task.prepared or self._rebuilt()
            except BaseException:
                self._failed.set()
                raise
            heat.result()
        _save_mesh(task.work / "rebuilt.npz", prepared.rebuilt)
        return prepared

    def _read_heat(self) -> None:
        if self._heat_worker is not None:
            arguments = ["heat", "0", "clean.npz", "heat.npz"]
            self._heat_worker.run(arguments, self._unwanted)

    def _unwanted(self) -> bool:
        # Asked beside the step shown on the bar.
        return self._failed.is_set() or self._progress.stopped()

    def _rebuilt(self) -> Prepared:
        work = self._task.work
        self._step("prepare", self._dense, "clean.npz", "prepared.npz")
        rebuilt = self._engine.rebuild(
            _triangle_mesh(work / "prepared.npz"),
            self._part,
            self._engine_work,
            self._progress.cancelled,
        )
        with numpy.load(work / "clean.npz") as clean:
            return Prepared(clean["points"], clean["triangles"], clean["detailed"], rebuilt)

    def _designed(self) -> Layout:
        task = self._task
        self._progress.enter("Designing the flow")
        files = ["surface.npz", "rebuilt.npz", "flow.npz"]
        if task.detail:
            files += ["heat.npz", str(task.detail), str(task.relief)]
        # The worker takes 0 for as many as the shape needs.
        final = part_quads(task.target_quads, task.planes) if task.target_quads else 0
        self._step("design", self._part, str(final), *files)
        with numpy.load(task.work / "flow.npz") as flow:
            return Layout(
                TriangleMesh(_tuples(flow["points"]), _tuples(flow["triangles"])),
                _tuples(flow["sharp"]),
                _tuples(flow["directions"]),
            )

    def _traced(self, layout: Layout) -> TriangleMesh:
        # What the engine leaves out of the surface shows as new borders.
        work, border = self._task.work, border_length(layout.mesh)
        traced = self._engine.trace(layout, self._engine_work, self._progress.cancelled)
        for _ in range(_TRACED_AGAIN):
            if border_length(traced) < border + _SAME_BORDER:
                break
            _save_mesh(work / "traced.npz", traced)
            self._step("release", 0, "traced.npz", "flow.npz")
            with numpy.load(work / "flow.npz") as flow:
                sharp = _tuples(flow["sharp"])
            if len(sharp) == len(layout.sharp):
                break
            layout = replace(layout, sharp=sharp)
            traced = self._engine.trace(layout, self._engine_work, self._progress.cancelled)
        return traced

    def _laid(self, placed: QuadMesh, prepared: Prepared) -> Quads:
        self._progress.enter("Laying the quads on the surface")
        work = self._task.work
        points, quads = numpy.array(placed.vertices), numpy.array(placed.faces)
        numpy.savez(work / "quads.npz", points=points, quads=quads)
        files = ("surface.npz", "clean.npz", "flow.npz", "quads.npz", "fitted.npz")
        self._step("fit", self._part, *files)
        # A cancel that arrives with the last file still means nothing is added.
        if self._progress.cancelled():
            raise ProgramCancelled("Cancelled.")
        with numpy.load(work / "fitted.npz") as fitted:
            return Quads(fitted["points"], fitted["quads"], prepared, fitted.get("paint"))


def _planes(task: Retopology) -> numpy.ndarray:
    planes = [(plane.axis, plane.place, plane.side) for plane in task.planes]
    return numpy.array(planes).reshape(-1, 3)


def _triangle_mesh(path: Path) -> TriangleMesh:
    with numpy.load(path) as mesh:
        return TriangleMesh(_tuples(mesh["points"]), _tuples(mesh["triangles"]))


def _save_mesh(path: Path, mesh: TriangleMesh) -> None:
    numpy.savez(path, points=numpy.array(mesh.vertices), triangles=numpy.array(mesh.triangles))


def _tuples(rows: numpy.ndarray) -> tuple[tuple, ...]:
    return tuple(map(tuple, rows.tolist()))
