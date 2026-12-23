# One retopology from start to finish on the worker thread: a background Blender thins the mesh,
# the engine rebuilds it, a background Blender designs the flow the quads follow, the engine fills
# it with quads and a background Blender lays them on the original.
import contextlib
import math
import shutil
import time
from collections.abc import Iterator, Sequence
from dataclasses import astuple, dataclass, field, replace
from itertools import islice
from pathlib import Path
from typing import Self

import numpy

from ..core.mirror import Plane, part_quads
from ..core.quads import Layout, TriangleMesh, border_length, input_triangles
from ..core.tuning import Tuning
from .files import Cancelled
from .heat import Heat, Strokes, run_worker, save_heat
from .jobs import Report
from .quad_engine import QuadEngine, QuadEngineCancelled, QuadEngineError

# The part of the bar each step takes.
_STEPS = {
    "Reading the mesh": (0.0, 0.12),
    "Preparing the surface": (0.12, 0.35),
    "Designing the flow": (0.35, 0.55),
    "Tracing the flow": (0.55, 0.85),
    "Placing the quads": (0.85, 0.95),
    "Laying the quads on the surface": (0.95, 1.0),
}
# How fast the bar moves inside a step whose program does not say how far it is.
_STEP_SECONDS = 25.0
# The share of the triangles asked for that a thinned mesh may lack.
_ENOUGH = 0.99
# How much the border may grow when the flow is traced, and how many times it is traced.
_SAME_BORDER, _TRACINGS = 1e-3, 3


@dataclass(frozen=True)
class Shape:
    # What is made of a mesh before its flow is designed, for the next run to start from: the part
    # with fewer triangles, where the creases are found, and what the engine rebuilds from it.
    lighter: TriangleMesh
    rebuilt: TriangleMesh | None = None


@dataclass(frozen=True)
class Quads:
    points: numpy.ndarray
    faces: numpy.ndarray
    shape: Shape
    # What was painted on the original, on each point of the quads.
    paint: numpy.ndarray | None = None


@dataclass(frozen=True)
class Creases:
    # The lines the quads would follow at each step of the slider, on the part that is made.
    steps: tuple[tuple[numpy.ndarray, ...], ...]
    shape: Shape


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
    target_quads: int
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
    # From an earlier run of the same mesh, planes and number of quads.
    shape: Shape | None = None
    strokes: Strokes | None = None
    drawing: Drawing | None = None
    tuning: Tuning = field(default_factory=Tuning)


class _Progress:
    # The programs run for a long time in silence, so the bar creeps towards the next step.
    def __init__(self, report: Report, cancelled: Cancelled) -> None:
        self._report = report
        self._cancelled = cancelled
        self._message = ""
        self._start = self._end = 0.0
        self._since = 0.0

    def enter(self, message: str) -> None:
        self._message = message
        self._start, self._end = _STEPS[message]
        self._since = time.monotonic()
        self._report(self._start, message)

    def cancelled(self) -> bool:
        share = 1 - math.exp((self._since - time.monotonic()) / _STEP_SECONDS)
        self._report(self._start + share * (self._end - self._start), self._message)
        return self._cancelled()


def retopologize(task: Retopology, report: Report, cancelled: Cancelled) -> Quads:
    with _working(task):
        return _retopologize(task, _Progress(report, cancelled))


def find_creases(task: Retopology, report: Report, cancelled: Cancelled) -> Creases:
    with _working(task):
        return _find_creases(task, _Progress(report, cancelled))


@contextlib.contextmanager
def _working(task: Retopology) -> Iterator[None]:
    task.work.mkdir(parents=True)
    try:
        yield
    finally:
        shutil.rmtree(task.work, ignore_errors=True)


def _find_creases(task: Retopology, progress: _Progress) -> Creases:
    target = _start(task, progress)
    lighter = _lighter(task, progress)
    files = ("surface.npz", "prepared.npz", "creases.npz")
    _blender(task, ["creases", str(target), *files], progress)
    with numpy.load(task.work / "creases.npz") as found:
        lines = iter(numpy.split(found["points"], found["ends"]))
        steps = tuple(tuple(islice(lines, count)) for count in found["in_step"].tolist())
    return Creases(steps, task.shape or Shape(lighter))


def _start(task: Retopology, progress: _Progress) -> int:
    # Writes what the background Blender reads and says how many quads the part that is made gets.
    work, target = task.work, part_quads(task.target_quads, task.planes)
    progress.enter("Reading the mesh")
    planes = numpy.array([(plane.axis, plane.place, plane.side) for plane in task.planes])
    planes = planes.reshape(-1, 3)
    given = {"points": task.points, "triangles": task.triangles, "planes": planes}
    given["tuning"] = numpy.array(astuple(task.tuning))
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
    return target


def _retopologize(task: Retopology, progress: _Progress) -> Quads:
    work, engine = task.work, QuadEngine(task.engine_files)
    target = _start(task, progress)
    lighter = _lighter(task, progress)
    surface = task.shape.rebuilt if task.shape is not None else None
    if surface is None:
        progress.enter("Preparing the surface")
        surface = engine.rebuild(lighter, target, work / "engine", progress.cancelled)
    _save_mesh(work / "rebuilt.npz", surface)
    progress.enter("Designing the flow")
    files = ("surface.npz", "prepared.npz", "rebuilt.npz", "flow.npz")
    _blender(task, ["design", str(target), *files, *_heat(task, progress)], progress)
    with numpy.load(work / "flow.npz") as flow:
        layout = Layout(
            TriangleMesh(_tuples(flow["points"]), surface.triangles),
            _tuples(flow["sharp"]),
            _tuples(flow["directions"]),
            tuple(flow["sizes"].tolist()),
        )

    progress.enter("Tracing the flow")
    traced = _traced(task, layout, progress)
    progress.enter("Placing the quads")
    placed = engine.place(traced, target, work / "engine", progress.cancelled)
    if any(len(face) != 4 for face in placed.faces):
        raise QuadEngineError("The engine left faces that are not quads.")

    progress.enter("Laying the quads on the surface")
    points, quads = numpy.array(placed.vertices), numpy.array(placed.faces)
    numpy.savez(work / "quads.npz", points=points, quads=quads)
    files = ("surface.npz", "rebuilt.npz", "quads.npz", "fitted.npz")
    _blender(task, ["fit", str(target), *files], progress)
    # A cancel that arrives with the last file still means nothing is added.
    if progress.cancelled():
        raise QuadEngineCancelled("Retopology cancelled.")
    with numpy.load(work / "fitted.npz") as fitted:
        shape = Shape(lighter, surface)
        return Quads(fitted["points"], fitted["quads"], shape, fitted.get("paint"))


def _traced(task: Retopology, layout: Layout, progress: _Progress) -> TriangleMesh:
    # What the engine leaves out of the surface shows as new borders.
    work, engine = task.work, QuadEngine(task.engine_files)
    border = border_length(layout.mesh)
    for _ in range(_TRACINGS):
        traced = engine.trace(layout, work / "engine", progress.cancelled)
        if border_length(traced) < border + _SAME_BORDER:
            break
        _save_mesh(work / "traced.npz", traced)
        files = ("rebuilt.npz", "traced.npz", "flow.npz")
        _blender(task, ["release", "0", *files], progress)
        with numpy.load(work / "flow.npz") as flow:
            layout = replace(layout, sharp=_tuples(flow["sharp"]))
    return traced


def _lighter(task: Retopology, progress: _Progress) -> TriangleMesh:
    if task.shape is not None:
        _save_mesh(task.work / "prepared.npz", task.shape.lighter)
        return task.shape.lighter
    files = ["surface.npz", "prepared.npz"]
    # Thinning a million triangles is slow, and the map was read from a copy already thinned.
    needed = _ENOUGH * min(input_triangles(task.target_quads), len(task.triangles))
    if task.heat is not None and len(task.heat.triangles) >= needed:
        files.append("heat.npz")
    _blender(task, ["prepare", str(task.target_quads), *files], progress)
    return _triangle_mesh(task.work / "prepared.npz")


def _heat(task: Retopology, progress: _Progress) -> list[str]:
    if not task.detail:
        return []
    if task.heat is None:
        _blender(task, ["heat", "0", "surface.npz", "heat.npz"], progress)
    return ["heat.npz", str(task.detail), str(task.relief)]


def _save_mesh(path: Path, mesh: TriangleMesh) -> None:
    numpy.savez(path, points=numpy.array(mesh.vertices), triangles=numpy.array(mesh.triangles))


def _triangle_mesh(path: Path) -> TriangleMesh:
    with numpy.load(path) as mesh:
        return TriangleMesh(_tuples(mesh["points"]), _tuples(mesh["triangles"]))


def _blender(task: Retopology, arguments: Sequence[str], progress: _Progress) -> None:
    run_worker(task.blender, arguments, task.work, progress.cancelled)


def _tuples(rows: numpy.ndarray) -> tuple[tuple, ...]:
    return tuple(map(tuple, rows.tolist()))
