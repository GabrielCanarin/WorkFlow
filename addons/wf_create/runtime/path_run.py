# One run of the reflow path in a Blender of its own: what it is asked, how it is started, how far
# it is and what it gives back, all of it as files in a folder.
import contextlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Self

import numpy

from ..core.mirror import Plane
from .files import Cancelled, write_text_atomic
from .heat import Heat, Strokes
from .programs import ProgramError, run_program
from .retopology import Cuts, Drawing

_WORKER = Path(__file__).resolve().parents[1] / "reflow_worker.py"
_MESH, _ASKED, _STAGE, _NOTES, _QUADS = (
    "mesh.npz",
    "asked.json",
    "stage.txt",
    "notes.txt",
    "quads.npz",
)
# The vectors are short: sharing them between threads takes longer than the sums.
_ONE_THREAD: Mapping[str, str] = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}


class Stage(StrEnum):
    # What a run is doing, in the order it is done.
    CLEAN = "clean"
    LINES = "lines"
    QUADS = "quads"
    ROWS = "rows"
    CHECK = "check"


@dataclass(frozen=True)
class PathTask:
    points: numpy.ndarray
    triangles: numpy.ndarray
    # None for as many as the shape needs.
    count: int | None
    # A Blender that runs the script and the arguments that come after.
    blender: tuple[str, ...]
    engine_files: Path
    planes: tuple[Plane, ...] = ()
    # From 0 to 1: how much the quads change size, and how high a detail stands to count.
    detail: float = 0.0
    relief: float = 0.0
    # Of some of the pieces of a larger mesh: the x of the middle of all of them.
    middle: float | None = None
    # Whether the user asked for so many quads.
    exact: bool = True
    # From 0 to 1: how many of the bumps to take out of the quads.
    smooth: float = 0.0
    strokes: Strokes | None = None
    drawing: Drawing | None = None
    cuts: Cuts | None = None
    # Whether it was cut out of a larger mesh, and the map of all of that one, so that the quads are
    # as large on both sides of a cut.
    cut_out: bool = False
    heat: Heat | None = None

    def save(self, folder: Path) -> None:
        given = {"points": self.points, "triangles": self.triangles}
        for asked in (self.strokes, self.drawing, self.cuts, self.heat):
            given |= {} if asked is None else asked.named()
        numpy.savez(folder / _MESH, **given)
        told = {
            "count": self.count,
            "blender": self.blender,
            "engine_files": str(self.engine_files),
            "planes": [(plane.axis, plane.place, plane.side) for plane in self.planes],
            "detail": self.detail,
            "relief": self.relief,
            "middle": self.middle,
            "exact": self.exact,
            "smooth": self.smooth,
            "cut_out": self.cut_out,
        }
        (folder / _ASKED).write_text(json.dumps(told), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> Self:
        told = json.loads((folder / _ASKED).read_text(encoding="utf-8"))
        told["blender"] = tuple(told["blender"])
        told["engine_files"] = Path(told["engine_files"])
        told["planes"] = tuple(Plane(*plane) for plane in told["planes"])
        with numpy.load(folder / _MESH) as mesh:
            given = {
                "strokes": Strokes.of(mesh),
                "drawing": Drawing.read(mesh),
                "cuts": Cuts.read(mesh),
                "heat": Heat.read(mesh),
            }
            return cls(mesh["points"], mesh["triangles"], **told, **given)


@dataclass(frozen=True)
class PathQuads:
    points: numpy.ndarray
    faces: numpy.ndarray
    # What the run did and when, and what it had to leave out.
    notes: str
    # What was painted on the mesh, on each point of the quads.
    paint: numpy.ndarray | None = None
    # The part each quad is of, where there are several.
    parts: numpy.ndarray | None = None

    def save(self, folder: Path) -> None:
        (folder / _NOTES).write_text(self.notes, encoding="utf-8")
        given = {"paint": self.paint, "parts": self.parts}
        given = {name: values for name, values in given.items() if values is not None}
        numpy.savez(folder / _QUADS, points=self.points, faces=self.faces, **given)

    @classmethod
    def load(cls, folder: Path) -> Self:
        with numpy.load(folder / _QUADS) as made:
            notes = (folder / _NOTES).read_text(encoding="utf-8")
            given = {name: made.get(name) for name in ("paint", "parts")}
            return cls(made["points"], made["faces"], notes, **given)


def tell_stage(folder: Path, stage: Stage) -> None:
    # Whoever reads it never sees half of it. It only moves a bar: a run is not lost over it.
    with contextlib.suppress(OSError):
        write_text_atomic(folder / _STAGE, stage)


def told_stage(folder: Path, last: Stage = Stage.CLEAN) -> Stage:
    try:
        return Stage((folder / _STAGE).read_text(encoding="ascii"))
    except (FileNotFoundError, PermissionError):
        # Not there yet, or being replaced.
        return last


def run_path(
    task: PathTask, folder: Path, cancelled: Cancelled, seen: Callable[[Stage], None]
) -> PathQuads:
    # In that folder, which is there and empty. `seen` hears of every stage once.
    task.save(folder)
    last = Stage.CLEAN
    seen(last)

    def stopped() -> bool:
        nonlocal last
        stage = told_stage(folder, last)
        if stage != last:
            last = stage
            seen(stage)
        return cancelled()

    run_program([*task.blender, _WORKER, "--"], folder, stopped, dict(_ONE_THREAD))
    if not (folder / _QUADS).is_file():
        raise ProgramError("The path ended without quads.")
    return PathQuads.load(folder)
