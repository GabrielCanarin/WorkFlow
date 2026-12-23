# One retopology from start to finish on the worker thread: a background Blender thins the mesh,
# the engine rebuilds it, a background Blender designs the flow the quads follow, the engine fills
# it with quads and a background Blender lays them on the original.
import contextlib
import math
import shutil
import time
from collections.abc import Iterator, Sequence
from dataclasses import astuple, dataclass, field
from itertools import islice
from pathlib import Path
from typing import Self

import numpy

from ..core.mirror import Plane, part_quads
from ..core.quads import Layout, TriangleMesh, input_triangles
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


@dataclass(frozen=True)
class Quads:
    points: numpy.ndarray
    faces: numpy.ndarray
    # What the engine made of the mesh before it knew the sizes: the next run can start from it.
    rebuilt: TriangleMesh
    # What was painted on the original, on each point of the quads.
    paint: numpy.ndarray | None = None


@dataclass(frozen=True)
class Creases:
    # The lines the quads would follow at each step of the slider, on the part that is made.
    steps: tuple[tuple[numpy.ndarray, ...], ...]
    # The surface they were found on: the next run can start from it.
    rebuilt: TriangleMesh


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
    rebuilt: TriangleMesh | None = None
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
    surface, target = _surface(task, progress)
    files = ("surface.npz", "rebuilt.npz", "creases.npz")
    _blender(task, ["creases", str(target), *files], progress)
    with numpy.load(task.work / "creases.npz") as found:
        lines = iter(numpy.split(found["points"], found["ends"]))
        steps = tuple(tuple(islice(lines, count)) for count in found["in_step"].tolist())
    return Creases(steps, surface)


def _surface(task: Retopology, progress: _Progress) -> tuple[TriangleMesh, int]:
    # The mesh as the engine rebuilds it and how many quads the part that is made gets.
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
    surface = task.rebuilt or _rebuilt(task, target, progress)
    points, triangles = numpy.array(surface.vertices), numpy.array(surface.triangles)
    numpy.savez(work / "rebuilt.npz", points=points, triangles=triangles)
    return surface, target


def _retopologize(task: Retopology, progress: _Progress) -> Quads:
    work, engine = task.work, QuadEngine(task.engine_files)
    surface, target = _surface(task, progress)
    progress.enter("Designing the flow")
    files = ("surface.npz", "rebuilt.npz", "flow.npz")
    _blender(task, ["design", str(target), *files, *_heat(task, progress)], progress)
    with numpy.load(work / "flow.npz") as flow:
        layout = Layout(
            TriangleMesh(_tuples(flow["points"]), surface.triangles),
            _tuples(flow["sharp"]),
            _tuples(flow["directions"]),
            tuple(flow["sizes"].tolist()),
        )

    progress.enter("Tracing the flow")
    traced = engine.trace(layout, work / "engine", progress.cancelled)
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
        return Quads(fitted["points"], fitted["quads"], surface, fitted.get("paint"))


def _rebuilt(task: Retopology, target: int, progress: _Progress) -> TriangleMesh:
    files = ["surface.npz", "prepared.npz"]
    # Thinning a million triangles is slow, and the map was read from a copy already thinned.
    needed = _ENOUGH * min(input_triangles(task.target_quads), len(task.triangles))
    if task.heat is not None and len(task.heat.triangles) >= needed:
        files.append("heat.npz")
    _blender(task, ["prepare", str(task.target_quads), *files], progress)
    progress.enter("Preparing the surface")
    prepared = _triangle_mesh(task.work / "prepared.npz")
    engine = QuadEngine(task.engine_files)
    return engine.rebuild(prepared, target, task.work / "engine", progress.cancelled)


def _heat(task: Retopology, progress: _Progress) -> list[str]:
    if not task.detail:
        return []
    if task.heat is None:
        _blender(task, ["heat", "0", "surface.npz", "heat.npz"], progress)
    return ["heat.npz", str(task.detail), str(task.relief)]


def _triangle_mesh(path: Path) -> TriangleMesh:
    with numpy.load(path) as mesh:
        return TriangleMesh(_tuples(mesh["points"]), _tuples(mesh["triangles"]))


def _blender(task: Retopology, arguments: Sequence[str], progress: _Progress) -> None:
    run_worker(task.blender, arguments, task.work, progress.cancelled)


def _tuples(rows: numpy.ndarray) -> tuple[tuple, ...]:
    return tuple(map(tuple, rows.tolist()))
