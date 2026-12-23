# One retopology from start to finish on the worker thread: a background Blender thins the mesh,
# the engine rebuilds it, a background Blender designs the flow the quads follow, the engine fills
# it with quads and a background Blender lays them on the original.
import contextlib
import math
import shutil
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import astuple, dataclass, field, replace
from pathlib import Path
from typing import Self

import numpy

from ..core.mirror import Plane, part_quads
from ..core.quads import Layout, QuadMesh, TriangleMesh, border_length
from ..core.tuning import Tuning
from .files import Cancelled
from .heat import Heat, Strokes, run_worker, save_heat
from .jobs import Report
from .quad_engine import QuadEngine, QuadEngineCancelled, QuadEngineError, QuadEngineStoppedError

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
# How much the border may grow when the flow is traced, and how many times it is traced.
_SAME_BORDER, _TRACINGS = 1e-3, 3
# The engine gives up on some knots of lines. Then only the creases this far apart are followed, in
# quads, starting with the most important. 0 is all of them.
_ROOMS = (0.0, 1.4, 3.0)


@dataclass(frozen=True)
class Lines:
    # One after the other: where each one ends and whether it closes.
    points: numpy.ndarray
    ends: numpy.ndarray
    closed: numpy.ndarray

    @classmethod
    def of(cls, lines: Sequence[tuple[numpy.ndarray, bool]]) -> Self:
        return cls(
            numpy.concatenate([numpy.zeros((0, 3)), *(points for points, _ in lines)]),
            numpy.cumsum([len(points) for points, _ in lines], dtype=int),
            numpy.array([closed for _, closed in lines], dtype=bool),
        )

    def each(self) -> list[tuple[numpy.ndarray, bool]]:
        parts = numpy.split(self.points, self.ends)[:-1]
        return list(zip(parts, self.closed.tolist(), strict=True))


def named_lines(**groups: Lines | None) -> dict[str, numpy.ndarray]:
    # As they go into a file, and back.
    return {
        f"{name}_{part}": values
        for name, lines in groups.items()
        if lines is not None
        for part, values in vars(lines).items()
    }


def saved_lines(saved: Mapping[str, numpy.ndarray], name: str) -> Lines:
    if f"{name}_ends" not in saved:
        return Lines.of([])
    return Lines(*(saved[f"{name}_{part}"] for part in ("points", "ends", "closed")))


@dataclass(frozen=True)
class Shape:
    # What is made of a mesh before its flow is designed, for the next run to start from: the part
    # with fewer triangles, its creases, the side of a quad on it and what the engine rebuilds.
    lighter: TriangleMesh
    creases: Lines
    quad: float
    rebuilt: TriangleMesh | None = None


@dataclass(frozen=True)
class Quads:
    points: numpy.ndarray
    faces: numpy.ndarray
    shape: Shape
    # What was painted on the original, on each point of the quads.
    paint: numpy.ndarray | None = None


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
    drawn: Lines | None = None
    # The creases the quads do not follow.
    erased: Lines | None = None
    tuning: Tuning = field(default_factory=Tuning)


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

    def _show(self, place: float) -> None:
        # A step that is done again does not take the bar back.
        self._reached = max(self._reached, place)
        self._report(self._reached, self._message)


def retopologize(task: Retopology, report: Report, cancelled: Cancelled) -> Quads:
    with _working(task):
        return _retopologize(task, _Progress(report, cancelled))


def find_shape(task: Retopology, report: Report, cancelled: Cancelled) -> Shape:
    # Only what is needed to show the creases.
    with _working(task):
        progress = _Progress(report, cancelled)
        _start(task, progress)
        return _shape(task, progress)


@contextlib.contextmanager
def _working(task: Retopology) -> Iterator[None]:
    task.work.mkdir(parents=True)
    try:
        yield
    finally:
        shutil.rmtree(task.work, ignore_errors=True)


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
    given |= named_lines(drawn=task.drawn, erased=task.erased)
    numpy.savez(work / "surface.npz", **given)
    if task.heat is not None:
        save_heat(work / "heat.npz", task.heat)
    return target


def _retopologize(task: Retopology, progress: _Progress) -> Quads:
    work, engine = task.work, QuadEngine(task.engine_files)
    target = _start(task, progress)
    shape = _shape(task, progress)
    if shape.rebuilt is None:
        progress.enter("Preparing the surface")
        rebuilt = engine.rebuild(shape.lighter, target, work / "engine", progress.cancelled)
        shape = replace(shape, rebuilt=rebuilt)
    _save_mesh(work / "rebuilt.npz", shape.rebuilt)
    numpy.savez(work / "creases.npz", quad=shape.quad, **named_lines(creases=shape.creases))
    placed = _placed(task, target, progress)
    if any(len(face) != 4 for face in placed.faces):
        raise QuadEngineError("The engine left faces that are not quads.")

    progress.enter("Laying the quads on the surface")
    points, quads = numpy.array(placed.vertices), numpy.array(placed.faces)
    numpy.savez(work / "quads.npz", points=points, quads=quads)
    files = ("surface.npz", "flow.npz", "quads.npz", "fitted.npz")
    _blender(task, ["fit", str(target), *files], progress)
    # A cancel that arrives with the last file still means nothing is added.
    if progress.cancelled():
        raise QuadEngineCancelled("Retopology cancelled.")
    with numpy.load(work / "fitted.npz") as fitted:
        return Quads(fitted["points"], fitted["quads"], shape, fitted.get("paint"))


def _placed(task: Retopology, target: int, progress: _Progress) -> QuadMesh:
    for room in _ROOMS[:-1]:
        with contextlib.suppress(QuadEngineStoppedError):
            return _placed_along(task, target, room, progress)
    return _placed_along(task, target, _ROOMS[-1], progress)


def _placed_along(task: Retopology, target: int, room: float, progress: _Progress) -> QuadMesh:
    progress.enter("Designing the flow")
    layout = _designed(task, target, room, progress)
    progress.enter("Tracing the flow")
    traced = _traced(task, layout, progress)
    progress.enter("Placing the quads")
    engine = QuadEngine(task.engine_files)
    return engine.place(traced, target, task.work / "engine", progress.cancelled)


def _designed(task: Retopology, target: int, room: float, progress: _Progress) -> Layout:
    files = ("surface.npz", "creases.npz", "rebuilt.npz", "flow.npz")
    given = ["design", str(target), str(room), *files, *_heat(task, progress)]
    _blender(task, given, progress)
    with numpy.load(task.work / "flow.npz") as flow:
        return Layout(
            TriangleMesh(_tuples(flow["points"]), _tuples(flow["triangles"])),
            _tuples(flow["sharp"]),
            _tuples(flow["directions"]),
            tuple(flow["sizes"].tolist()),
        )


def _traced(task: Retopology, layout: Layout, progress: _Progress) -> TriangleMesh:
    # What the engine leaves out of the surface shows as new borders.
    work, engine = task.work, QuadEngine(task.engine_files)
    border = border_length(layout.mesh)
    for _ in range(_TRACINGS):
        traced = engine.trace(layout, work / "engine", progress.cancelled)
        if border_length(traced) < border + _SAME_BORDER:
            break
        _save_mesh(work / "traced.npz", traced)
        _blender(task, ["release", "0", "traced.npz", "flow.npz"], progress)
        with numpy.load(work / "flow.npz") as flow:
            sharp = _tuples(flow["sharp"])
        if len(sharp) == len(layout.sharp):
            break
        layout = replace(layout, sharp=sharp)
    return traced


def _shape(task: Retopology, progress: _Progress) -> Shape:
    if task.shape is not None:
        return task.shape
    files = ("surface.npz", "prepared.npz")
    _blender(task, ["prepare", str(task.target_quads), *files], progress)
    with numpy.load(task.work / files[1]) as made:
        lighter = TriangleMesh(_tuples(made["points"]), _tuples(made["triangles"]))
        return Shape(lighter, saved_lines(made, "creases"), float(made["quad"]))


def _heat(task: Retopology, progress: _Progress) -> list[str]:
    if not task.detail:
        return []
    if not (task.work / "heat.npz").is_file():
        _blender(task, ["heat", "0", "surface.npz", "heat.npz"], progress)
    return ["heat.npz", str(task.detail), str(task.relief)]


def _save_mesh(path: Path, mesh: TriangleMesh) -> None:
    numpy.savez(path, points=numpy.array(mesh.vertices), triangles=numpy.array(mesh.triangles))


def _blender(task: Retopology, arguments: Sequence[str], progress: _Progress) -> None:
    run_worker(task.blender, arguments, task.work, progress.cancelled)


def _tuples(rows: numpy.ndarray) -> tuple[tuple, ...]:
    return tuple(map(tuple, rows.tolist()))
