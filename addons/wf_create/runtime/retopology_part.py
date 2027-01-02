# The steps of a retopology over one surface, with their files in a folder of their own: the whole
# mesh, one side of it, or a small part that gets quads of its own.
import contextlib
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from queue import Queue

import numpy

from ..core.quads import Layout, QuadMesh, TriangleMesh, border_length, surface_faces
from .files import Cancelled
from .programs import GeometryWorker, ProgramError
from .quad_engine import QuadEngine

RIMS = "rims.npz"
# How much the border may grow when the flow is traced, and how often it is traced again.
_SAME_BORDER, _TRACED_AGAIN = 1e-3, 2
# How many quads the engine makes for each one that stays. Rows taken out later leave irregular
# vertices and winding rows behind, so there are few to take out. The number of quads decides by a
# hair how the rows connect: several are tried and the calmest layout is kept.
_SPARE_QUADS = (1.1, 1.2, 1.3, 1.4)
# With sizes the user painted there are more, or none would be left to take from the cold places.
SPARE_FOR_SIZES = (1.4, 1.6, 1.8, 2.0)


class Idle:
    # The workers with nothing to do, for what can be done at the same time.
    def __init__(self, workers: Sequence[GeometryWorker]) -> None:
        self._free: Queue[GeometryWorker] = Queue()
        for worker in workers:
            self._free.put(worker)

    @contextlib.contextmanager
    def one(self, run: "PartRun") -> Iterator["PartRun"]:
        with self._next() as worker:
            yield replace(run, worker=worker)

    def run(self, arguments: Sequence[str], cancelled: Cancelled) -> None:
        # As one worker: each step goes to the first that is free, which waits for no program.
        with self._next() as worker:
            worker.run(arguments, cancelled)

    @contextlib.contextmanager
    def _next(self) -> Iterator[GeometryWorker]:
        worker = self._free.get()
        try:
            yield worker
        except ProgramError:
            # One that closed is free at once, and every step would go to it and break.
            worker.ready_again()
            raise
        finally:
            self._free.put(worker)


@dataclass(frozen=True)
class PartRun:
    worker: "GeometryWorker | Idle"
    engine: QuadEngine
    # Of the whole retopology, where the worker looks for files, and the folder inside it.
    work: Path
    cancelled: Cancelled
    idle: "Idle"
    folder: str = ""
    # How many quads to make for each one that stays, each number in a layout of its own.
    spare: tuple[float, ...] = _SPARE_QUADS
    # Whether it is over a part of a mesh that was cut, whose small openings stay.
    cut_out: bool = False

    def inside(self, folder: str) -> "PartRun":
        (self.work / folder).mkdir(parents=True, exist_ok=True)
        return replace(self, folder=f"{folder}/")

    def path(self, name: str) -> Path:
        return self.work / self.folder / name

    def file(self, name: str) -> str:
        # As the worker knows it.
        return f"{self.folder}{name}"

    def step(self, name: str, quads: int, *arguments: str) -> None:
        self.worker.run([name, str(quads), *arguments], self.cancelled)

    def rebuilt(self, dense: int, quads: int) -> TriangleMesh:
        # From the clean mesh, with as many triangles as the quads need.
        files = self.file("clean.npz"), self.file("prepared.npz")
        self.step("prepare", dense, *files, *(("cut_out",) if self.cut_out else ()))
        prepared = _triangle_mesh(self.path("prepared.npz"))
        # The worker has nothing else to do while the engine rebuilds the surface.
        with ThreadPoolExecutor(1) as beside:
            rims = beside.submit(self.find_rims)
            rebuilt = self.engine.rebuild(
                prepared, surface_faces(quads), self._engine_work, self.cancelled
            )
            rims.result()
        return rebuilt

    def find_rims(self) -> None:
        self.step("find_rims", 0, self.file("clean.npz"), self.file(RIMS))

    def even_out(self, name: str, faces: int) -> None:
        # The mesh in that file, with so many even triangles.
        mesh = _triangle_mesh(self.path(name))
        save_mesh(
            self.path(name), self.engine.rebuild(mesh, faces, self._engine_work, self.cancelled)
        )

    def layout(self) -> Layout:
        with numpy.load(self.path("flow.npz")) as flow:
            return Layout(
                TriangleMesh(_tuples(flow["points"]), _tuples(flow["triangles"])),
                _tuples(flow["sharp"]),
                _tuples(flow["directions"]),
            )

    def traced(self, layout: Layout) -> TriangleMesh:
        # What the engine leaves out of the surface shows as new borders.
        border = border_length(layout.mesh)
        traced = self.engine.trace(layout, self._engine_work, self.cancelled)
        # Loose pieces that lost something were traced once more already.
        again = 0 if self.engine.in_pieces(layout.mesh) else _TRACED_AGAIN
        for _ in range(again):
            if border_length(traced) < border + _SAME_BORDER:
                break
            save_mesh(self.path("traced.npz"), traced)
            self.step("release", 0, self.file("traced.npz"), self.file("flow.npz"))
            sharp = self.layout().sharp
            if len(sharp) == len(layout.sharp):
                break
            layout = replace(layout, sharp=sharp)
            traced = self.engine.trace(layout, self._engine_work, self.cancelled)
        return traced

    def corners(self, traced: TriangleMesh) -> list[int]:
        return self.engine.corners(traced, self._engine_work)

    def place(self, traced: TriangleMesh, quads: int, border: numpy.ndarray | None = None) -> None:
        # Into a file for the worker.
        fixed = () if border is None else _tuples(border)
        placed = self.engine.place(traced, quads, self._engine_work, self.cancelled, fixed)
        if any(len(face) != 4 for face in placed.faces):
            raise ProgramError("The engine left faces that are not quads.")
        _save_quads(self.path("quads.npz"), placed)

    def place_calmest(self, traced: TriangleMesh, most: int, given: str, plain: str) -> None:
        # Several layouts laid on the surface of `given`, and the calmest one kept: at most so many
        # quads, and otherwise in proportion to those the flow was designed for.
        with numpy.load(self.path("flow.npz")) as flow:
            final = int(flow["target_quads"])
        sizes = sorted({min(most, round(share * final)) for share in self.spare})

        def laid(quads: int) -> tuple[str, str]:
            layout, output = self.file(f"quads{quads}.npz"), self.file(f"laid{quads}.npz")
            # Each in a copy of what `trace` left, because the engine names its files itself.
            apart = replace(self, folder=self.file(f"placed{quads}/"))
            self.engine.copied(self._engine_work, apart.path("engine"))
            apart.place(traced, quads)
            apart.path("quads.npz").replace(self.work / layout)
            with self.idle.one(self) as run:
                names = map(self.file, ("clean.npz", "flow.npz"))
                run.step("fit", most, given, *names, layout, output)
            return layout, output

        with ThreadPoolExecutor(len(sizes)) as beside:
            files = [name for pair in beside.map(laid, sizes) for name in pair]
        self.step("calmest", 0, *map(self.file, ("quads.npz", plain)), *files)

    @property
    def _engine_work(self) -> Path:
        return self.path("engine")


def save_mesh(path: Path, mesh: TriangleMesh, **more: numpy.ndarray) -> None:
    points, triangles = numpy.array(mesh.vertices), numpy.array(mesh.triangles)
    numpy.savez(path, points=points, triangles=triangles, **more)


def _save_quads(path: Path, mesh: QuadMesh) -> None:
    numpy.savez(path, points=numpy.array(mesh.vertices), quads=numpy.array(mesh.faces))


def _triangle_mesh(path: Path) -> TriangleMesh:
    with numpy.load(path) as mesh:
        return TriangleMesh(_tuples(mesh["points"]), _tuples(mesh["triangles"]))


def _tuples(rows: numpy.ndarray) -> tuple[tuple, ...]:
    return tuple(map(tuple, rows.tolist()))
