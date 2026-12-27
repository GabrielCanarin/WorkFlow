# The steps of a retopology over one surface, with their files in a folder of their own: the whole
# mesh, one side of it, or a small part that gets quads of its own.
from dataclasses import dataclass, replace
from pathlib import Path

import numpy

from ..core.quads import Layout, QuadMesh, TriangleMesh, border_length, surface_faces
from .files import Cancelled
from .programs import GeometryWorker, ProgramError
from .quad_engine import QuadEngine

# How much the border may grow when the flow is traced, and how often it is traced again.
_SAME_BORDER, _TRACED_AGAIN = 1e-3, 2


@dataclass(frozen=True)
class PartRun:
    worker: GeometryWorker
    engine: QuadEngine
    # Of the whole retopology, where the worker looks for files, and the folder inside it.
    work: Path
    cancelled: Cancelled
    folder: str = ""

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
        self.step("prepare", dense, self.file("clean.npz"), self.file("prepared.npz"))
        prepared = _triangle_mesh(self.path("prepared.npz"))
        return self.engine.rebuild(
            prepared, surface_faces(quads), self._engine_work, self.cancelled
        )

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
        for _ in range(_TRACED_AGAIN):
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

    def place(self, traced: TriangleMesh, border: numpy.ndarray | None = None) -> None:
        # Into a file for the worker, as many as the flow was designed for.
        with numpy.load(self.path("flow.npz")) as flow:
            quads = int(flow["laid"])
        fixed = () if border is None else _tuples(border)
        placed = self.engine.place(traced, quads, self._engine_work, self.cancelled, fixed)
        if any(len(face) != 4 for face in placed.faces):
            raise ProgramError("The engine left faces that are not quads.")
        _save_quads(self.path("quads.npz"), placed)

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
