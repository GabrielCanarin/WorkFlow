# One retopology from start to finish on the worker thread: a background Blender cleans the mesh,
# the engine rebuilds it, Blender designs the flow the quads follow, the engine fills it with quads
# and Blender takes out the ones the shape does not need and holds its strong corners.
import contextlib
import os
import shutil
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Self

import numpy

from ..core.mirror import Plane, part_quads
from ..core.quads import Layout, TriangleMesh, dense_quads
from .beside import Beside
from .corner_run import PLAIN, CornerRun
from .files import Cancelled
from .heat import Heat, Strokes, save_heat
from .jobs import Report
from .programs import GeometryWorker, ProgramCancelled, ProgramError
from .progress import Progress
from .quad_engine import QuadEngine
from .retopology_part import RIMS, SPARE_FOR_SIZES, Idle, PartRun, save_mesh
from .shape_files import ShapeFiles, waited
from .twin_run import Asked, Twin, TwinRun, found_twin, save_twin, saved_twin

# The part of the bar each step takes.
_STEPS = {
    "Cleaning the mesh": (0.0, 0.25),
    "Preparing the surface": (0.25, 0.4),
    "Designing the flow": (0.4, 0.65),
    "Tracing the flow": (0.65, 0.85),
    "Placing the quads": (0.85, 0.95),
    "Laying the quads on the surface": (0.95, 1.0),
}
# How many Blenders are open at once, where there are so many processors.
_MOST_AT_ONCE = 6


@dataclass(frozen=True)
class Prepared:
    # The mesh without its tears and its small relief, where its points were with the relief, and
    # what the engine made of it before it knew the sizes. The next run of the same mesh can start
    # from here.
    points: numpy.ndarray
    triangles: numpy.ndarray
    detailed: numpy.ndarray
    # The whole mesh, the part beside its mirrors or the side of the twin that was made.
    rebuilt: TriangleMesh
    # Of a mesh without mirrors whose sides are nearly alike.
    twin: Twin | None = None


@dataclass(frozen=True)
class Quads:
    points: numpy.ndarray
    faces: numpy.ndarray
    # None when the next run cannot start from this one.
    prepared: Prepared | None
    # What was painted on the original, on each point of the quads.
    paint: numpy.ndarray | None = None
    # The part each quad is of, where the user cut the mesh into several.
    parts: numpy.ndarray | None = None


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

    @classmethod
    def read(cls, saved: Mapping[str, numpy.ndarray]) -> Self | None:
        if "line_ends" not in saved:
            return None
        return cls(saved["line_points"], saved["line_ends"], saved["line_closed"])

    def named(self) -> dict[str, numpy.ndarray]:
        # As `read` and `services/step_files.py` read it.
        return {
            "line_points": self.points,
            "line_ends": self.ends,
            "line_closed": self.closed,
        }


type CutKind = tuple[bool, bool, bool]


@dataclass(frozen=True)
class Cuts:
    # Where the user cuts the mesh into parts.
    lines: Drawing
    # By cut, whether the mirrors that are on leave their other side as it is, whether it goes
    # around a place that stays whole, and whether it is through a wall behind the cut before it.
    kinds: numpy.ndarray

    @classmethod
    def of(cls, cuts: Sequence[tuple[numpy.ndarray, bool, CutKind]]) -> Self | None:
        lines = Drawing.of([(points, closed) for points, closed, _ in cuts])
        return lines and cls(lines, numpy.array([kind for *_, kind in cuts], dtype=bool))

    @classmethod
    def read(cls, saved: Mapping[str, numpy.ndarray]) -> Self | None:
        if "cut_kinds" not in saved:
            return None
        given = {f"line_{name}": saved[f"cut_{name}"] for name in ("points", "ends", "closed")}
        return cls(Drawing.read(given), saved["cut_kinds"])

    def named(self) -> dict[str, numpy.ndarray]:
        lines = self.lines.named().items()
        named = {name.replace("line", "cut"): values for name, values in lines}
        return named | {"cut_kinds": self.kinds}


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
    cuts: Cuts | None = None
    # From 0 to 1: how many of the bumps to take out of the quads.
    smooth: float = 0.0
    # Whether it is a part of a mesh that was cut. Its small openings stay, and it is made once more
    # when it comes with far fewer quads than asked for.
    cut_out: bool = False
    # What somebody else finds out about the shape while the retopology goes on.
    shape: ShapeFiles | None = None
    # Blenders that wait in the work folder already, as many as `workers_wanted`. Whoever opened
    # them closes them and deletes the folder.
    opened: tuple[GeometryWorker, ...] = ()


def retopologize(task: Retopology, report: Report, cancelled: Cancelled) -> Quads:
    progress = Progress(report, cancelled, _STEPS)
    task.work.mkdir(parents=True, exist_ok=bool(task.opened))
    # Opened first, the Blenders are ready by the time the mesh is.
    wanted = () if task.opened else workers_wanted(task.blender, task.work)
    try:
        with _all(wanted) as fresh:
            workers = task.opened or fresh
            worker, second, other, *_ = workers
            engine = QuadEngine(task.engine_files)
            idle = Idle([worker, *workers[2:]])
            run = PartRun(worker, engine, task.work, progress.cancelled, idle, cut_out=task.cut_out)
            if task.heat is not None:
                run = replace(run, spare=SPARE_FOR_SIZES)
            # Asked beside the step shown on the bar.
            with Beside(replace(run, cancelled=progress.stopped), second) as others:
                return _Run(task, progress, run, others, other).quads()
    finally:
        if not task.opened:
            shutil.rmtree(task.work, ignore_errors=True)


def workers_wanted(blender: Sequence[str], work: Path) -> list[GeometryWorker]:
    names = ("geometry", "beside", "other", *(f"more{each}" for each in range(_more())))
    return [GeometryWorker(blender, work, name) for name in names]


class _Run:
    def __init__(
        self,
        task: Retopology,
        progress: Progress,
        run: PartRun,
        beside: Beside,
        other: GeometryWorker,
    ) -> None:
        self._task = task
        self._progress = progress
        self._whole = run
        self._beside = beside
        self._other = other
        self._corners = CornerRun(run, beside, task.target_quads, close=task.cut_out)
        # Of the whole mesh, and of the part beside the mirrors.
        self._dense = dense_quads(task.target_quads)
        self._part = part_quads(self._dense, task.planes)
        # None when the map of the detail is known or not wanted.
        self._heat: Future[None] | None = None

    def quads(self) -> Quads:
        self._progress.enter("Cleaning the mesh")
        self._write_task()
        self._write_clean()
        if self._task.detail and self._task.heat is None:
            self._heat = self._beside.later("heat", 0, "clean.npz", "heat.npz")
        self._corners.read(self._given_corners if self._task.shape else None)
        twin = self._twin()
        if twin is not None:
            with contextlib.suppress(ProgramError):
                return self._finished(*self._twin_quads(twin))
        return self._finished(*self._plain_quads())

    def _plain_quads(self) -> tuple[Prepared, str]:
        prepared = self._prepared()
        layout = self._designed()
        self._progress.enter("Tracing the flow")
        traced = self._whole.traced(layout)
        self._progress.enter("Placing the quads")
        self._whole.place_calmest(traced, self._part, "surface.npz", PLAIN)
        self._progress.enter("Laying the quads on the surface")
        following = self._corners.follow(self._whole, self._part)
        files = ("surface.npz", "clean.npz", "flow.npz", "quads.npz")

        def lay(share: float, output: str) -> None:
            # The calmest layout is laid already.
            if share < 1:
                self._whole.step("fit", self._part, *files, output, str(share))

        return prepared, self._corners.held(lay, following.result, following)

    def _twin(self) -> Twin | None:
        # Asked only of a mesh without a mirror and with nothing drawn on it: what is drawn on one
        # side is meant for that side. Who knows the shape already says whether both have the same.
        task = self._task
        drawn = task.strokes is not None or task.drawing is not None
        if task.planes or (drawn and task.shape is None):
            return None
        if task.shape is not None:
            return self._given_twin(task.shape)
        if task.prepared is None:
            heat = ("heat.npz",) if task.heat is not None else ()
            return found_twin(self._whole, self._dense, task.target_quads or 0, *heat)
        if twin := task.prepared.twin:
            save_twin(self._whole, twin)
        return twin

    def _twin_quads(self, twin: Twin) -> tuple[Prepared, str]:
        task = self._task
        half = (Plane(0, twin.place),)
        asked = Asked(
            self._dense,
            part_quads(self._dense, half),
            part_quads(task.target_quads, half) if task.target_quads else 0,
            (str(task.detail), str(task.relief)) if task.detail else (),
            self._guides,
        )
        known = task.prepared.rebuilt if task.prepared else None
        run = TwinRun(self._whole, self._other, asked, self._progress.enter, self._corners)
        twin, rebuilt = run.made(twin, known, self._heat)
        best = run.held(twin.side)
        return self._kept(rebuilt, twin), best

    def _write_task(self) -> None:
        task = self._task
        given = {"points": task.points, "triangles": task.triangles, "planes": _planes(task)}
        given["smooth"] = numpy.array(task.smooth)
        for asked in (task.strokes, task.drawing):
            given |= {} if asked is None else asked.named()
        numpy.savez(task.work / "surface.npz", **given)
        if task.heat is not None:
            save_heat(task.work / "heat.npz", task.heat)

    def _write_clean(self) -> None:
        task = self._task
        if task.shape is not None:
            self._copy(task.shape.clean, task.work / "clean.npz")
            return
        if task.prepared is None:
            self._whole.step("clean", self._dense, "surface.npz", "clean.npz")
            return
        names = ("points", "triangles", "detailed")
        clean = {name: getattr(task.prepared, name) for name in names}
        numpy.savez(task.work / "clean.npz", planes=_planes(task), **clean)

    def _prepared(self) -> Prepared:
        self._progress.enter("Preparing the surface")
        prepared = self._task.prepared
        if prepared is None or prepared.twin is not None:
            prepared = self._kept(self._whole.rebuilt(self._dense, self._part))
        else:
            self._whole.find_rims()
        save_mesh(self._task.work / "rebuilt.npz", prepared.rebuilt)
        if self._heat is not None:
            self._heat.result()
        return prepared

    def _kept(self, rebuilt: TriangleMesh, twin: Twin | None = None) -> Prepared:
        with numpy.load(self._task.work / "clean.npz") as clean:
            names = ("points", "triangles", "detailed")
            return Prepared(*(clean[name] for name in names), rebuilt, twin)

    def _designed(self) -> Layout:
        task = self._task
        self._progress.enter("Designing the flow")
        files = ["surface.npz", RIMS, "rebuilt.npz", self._guides(), "flow.npz"]
        if task.detail:
            files += ["heat.npz", str(task.detail), str(task.relief)]
        # The worker takes 0 for as many as the shape needs.
        final = part_quads(task.target_quads, task.planes) if task.target_quads else 0
        self._whole.step("design", self._part, str(final), *files)
        return self._whole.layout()

    def _given_twin(self, shape: ShapeFiles) -> Twin | None:
        if shape.twin is None:
            return None
        self._copy(shape.twin, self._task.work / "twin.npz")
        return saved_twin(self._whole)

    def _given_corners(self, output: Path, cancelled: Cancelled) -> None:
        shutil.copyfile(waited(self._task.shape.corners, cancelled), output)

    def _guides(self) -> str:
        # Asked for right before the flow is designed: they take the longest to find.
        shape = self._task.shape
        return "" if shape is None else str(waited(shape.guides, self._progress.stopped))

    def _copy(self, given: Future[Path], output: Path) -> None:
        shutil.copyfile(waited(given, self._progress.stopped), output)

    def _finished(self, prepared: Prepared, best: str) -> Quads:
        # A cancel that arrives with the last file still means nothing is added.
        if self._progress.cancelled():
            raise ProgramCancelled("Cancelled.")
        with numpy.load(self._task.work / best) as made:
            return Quads(made["points"], made["quads"], prepared, made.get("paint"))


def _more() -> int:
    # Beside the one of each side and the one for the corners.
    return max(0, min(os.cpu_count() or 1, _MOST_AT_ONCE) - 3)


@contextlib.contextmanager
def _all(workers: Sequence[GeometryWorker]) -> Iterator[Sequence[GeometryWorker]]:
    with contextlib.ExitStack() as opened:
        yield [opened.enter_context(worker) for worker in workers]


def _planes(task: Retopology) -> numpy.ndarray:
    planes = [(plane.axis, plane.place, plane.side) for plane in task.planes]
    return numpy.array(planes).reshape(-1, 3)
