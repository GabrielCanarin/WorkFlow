# What is done first with any mesh, once for the whole retopology: the clean surface, its corners
# and whether its two sides are alike. Everything goes on beside whoever asked for it.
import contextlib
import threading
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy

from ..core.mirror import Plane
from .files import Cancelled
from .programs import GeometryWorker

# How fine the surface is kept, as the dense quads it is made for.
_PLAIN, _FINEST = 12_000, 40_000
# Shapes need some 2,600 to 5,200 quads. With more than this most of them get the finest surface.
_MANY = 7_000
# With so many times the quads a shape needs its smallest forms show too.
_RICH = 2
# In degrees: the sides are alike as they are when the mesh has to be turned less than this.
_UPRIGHT = 1.0
_SURFACE, _CLEAN, _CORNERS, _TWIN = "surface.npz", "clean.npz", "corners.npz", "twin.npz"


@dataclass(frozen=True)
class CleanShape:
    file: Future[Path]
    dense_quads: int
    # The quads the shape needs, and whether so many more were asked for that small forms show.
    needed: int
    rich: bool
    # Half the width of the gaps that are closed between thin layers, None for any other shape.
    closed: float | None = None
    # Where the layers are too thin to keep them apart: how many quads it would take.
    layers_need: int | None = None


class ShapeRun:
    def __init__(
        self, blender: Sequence[str], folder: Path, other: GeometryWorker, cancelled: Cancelled
    ) -> None:
        # The surface and its corners are made by a Blender of its own, the rest by `other`.
        self.folder = folder = folder.resolve()
        folder.mkdir(parents=True, exist_ok=True)
        self._own, self._other = GeometryWorker(blender, folder, "shape"), other
        self._cancelled = cancelled
        self._finest, self._dropped = False, threading.Event()
        self._opened = contextlib.ExitStack()

    def __enter__(self) -> Self:
        with contextlib.ExitStack() as opened:
            opened.enter_context(self._own)
            self._beside = opened.enter_context(ThreadPoolExecutor(1))
            self._more = opened.enter_context(ThreadPoolExecutor(1))
            self._opened = opened.pop_all()
        return self

    def __exit__(self, *failure: object) -> None:
        self._dropped.set()
        self._opened.__exit__(*failure)

    def begin(
        self,
        points: numpy.ndarray,
        triangles: numpy.ndarray,
        planes: Sequence[Plane],
        target_quads: int | None,
    ) -> None:
        # With the surface most shapes want for so many quads, before it is known how many this one
        # needs. A wrong guess only costs time.
        sides = numpy.array([(plane.axis, plane.place, plane.side) for plane in planes], float)
        given = {"points": points, "triangles": triangles, "smooth": numpy.array(0.0)}
        numpy.savez(self.folder / _SURFACE, planes=sides.reshape(-1, 3), **given)
        self._finest = (target_quads or 0) > _MANY
        self._file = self._cleaned(self._finest)
        self._needed = self._more.submit(self._measured)

    @property
    def needed(self) -> int:
        # How many quads the shape itself asks for.
        return self._needed.result()

    def clean(self, target_quads: int, *, sheets: bool = False) -> CleanShape:
        # Of the mesh it began with. `sheets` are open ones, which the surface keeps as they are.
        rich = target_quads > _RICH * self.needed
        dense = _FINEST if rich else _PLAIN
        closed = layers_need = None
        if not sheets:
            closed, layers_need = self._layers(target_quads, dense)
        if rich != self._finest or closed is not None:
            self._finest = rich
            self._file = self._cleaned(rich, closed)
        return CleanShape(self._file, dense, self.needed, rich, closed, layers_need)

    def corners(self, clean: Path, dense_quads: int) -> Future[Path]:
        # In the folder of that surface, which may be another one than its own.
        output = clean.with_name(_CORNERS)
        return self._beside.submit(self._made, self._own, output, "corners", dense_quads, clean)

    def twin(
        self, clean: Path, shape: CleanShape, target_quads: int, known: Plane | None = None
    ) -> Future[Path]:
        # `known` is a plane both sides are alike around, or the one side that is made.
        output = clean.with_name(_TWIN)
        if known is not None:
            return self._more.submit(_saved_twin, clean, output, known)
        # Much finer than the shape needs, what differs shows at the size of the quads asked for.
        size = target_quads if shape.rich else 0
        step = ("compare", shape.dense_quads, size, clean)
        return self._more.submit(self._made, self._other, output, *step)

    def _cleaned(self, finest: bool, closed: float | None = None) -> Future[Path]:
        # Nobody waits for the one before any more.
        self._dropped.set()
        self._dropped = dropped = threading.Event()
        dense, output = _FINEST if finest else _PLAIN, self.folder / _CLEAN
        gap = [] if closed is None else [f"{closed:.3f}"]

        def made() -> Path:
            self._own.ready_again()
            files = [str(self.folder / _SURFACE), str(output)]
            self._own.run(
                ["clean", str(dense), *files, *gap],
                lambda: dropped.is_set() or self._cancelled(),
            )
            return output

        return self._beside.submit(made)

    def _made(self, worker: GeometryWorker, output: Path, *step: object) -> Path:
        worker.run([*map(str, step), str(output)], self._cancelled)
        return output

    def _measured(self) -> int:
        output = self.folder / "needed.npy"
        self._made(self._other, output, "measure", _PLAIN, self.folder / _SURFACE)
        return int(numpy.load(output))

    def _layers(self, target_quads: int, dense: int) -> tuple[float | None, int | None]:
        step = ("look_for_layers", dense, target_quads, self.folder / _SURFACE)
        output = self.folder / "layers.npz"
        self._more.submit(self._made, self._other, output, *step).result()
        with numpy.load(output) as found:
            closed = float(found["closed"]) if "closed" in found else None
            return closed, int(found["needed"]) if "needed" in found else None


def sides_alike(twin: Path) -> bool:
    # Without turning the mesh first.
    with numpy.load(twin) as found:
        return bool(found["alike"]) and abs(float(found["turn"])) < _UPRIGHT


def _saved_twin(clean: Path, output: Path, plane: Plane) -> Path:
    with numpy.load(clean) as surface:
        apart = numpy.zeros(len(surface["points"]), dtype=bool)
    # Only a mirror across the first axis can be made from one side.
    alike = numpy.array(plane.axis == 0)
    numpy.savez(output, alike=alike, turn=0.0, place=float(plane.place), apart=apart)
    return output
