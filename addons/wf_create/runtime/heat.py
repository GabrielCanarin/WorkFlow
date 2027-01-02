# The heat map of a mesh, read by a background Blender: where it asks for small quads and where for
# large ones.
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy

from .files import Cancelled
from .programs import GeometryWorker


@dataclass(frozen=True)
class Heat:
    # A lighter copy of the mesh and, for each of its points, how hot it is at each relief.
    points: numpy.ndarray
    triangles: numpy.ndarray
    levels: numpy.ndarray

    @classmethod
    def read(cls, saved: Mapping[str, numpy.ndarray]) -> Self | None:
        if "heat_levels" not in saved:
            return None
        return cls(saved["heat_points"], saved["heat_triangles"], saved["heat_levels"])

    def named(self) -> dict[str, numpy.ndarray]:
        # As `read` reads it, beside the mesh itself.
        return {
            "heat_points": self.points,
            "heat_triangles": self.triangles,
            "heat_levels": self.levels,
        }


@dataclass(frozen=True)
class Strokes:
    # What was painted over the map on each point of the mesh, and which way the point faces.
    facing: numpy.ndarray
    paint: numpy.ndarray
    # Where it was painted, when that is not on the points of the mesh.
    places: numpy.ndarray | None = None

    @classmethod
    def of(cls, saved: Mapping[str, numpy.ndarray]) -> Self | None:
        if "paint" not in saved:
            return None
        return cls(saved["facing"], saved["paint"], saved.get("paint_places"))

    def named(self) -> dict[str, numpy.ndarray]:
        # As `of` and `services/step_files.py` read it.
        given = {"facing": self.facing, "paint": self.paint}
        return given if self.places is None else given | {"paint_places": self.places}


@dataclass(frozen=True)
class HeatTask:
    points: numpy.ndarray
    triangles: numpy.ndarray
    # Where to read the map for the screen: the vertices of the mesh shown there and their normals.
    places: numpy.ndarray
    facing: numpy.ndarray
    # A Blender that runs the script and the arguments that come after.
    blender: tuple[str, ...]
    # A folder of this run alone, deleted at the end.
    work: Path
    # The map, when the mesh already has one and only the places are new.
    known: Heat | None = None


@dataclass(frozen=True)
class Painting:
    heat: Heat
    # The levels at the places.
    shown: numpy.ndarray


def paint(task: HeatTask, cancelled: Cancelled) -> Painting:
    work = task.work
    work.mkdir(parents=True)
    try:
        with GeometryWorker(task.blender, work) as worker:
            numpy.savez(work / "places.npz", places=task.places, facing=task.facing)
            if task.known is None:
                numpy.savez(work / "surface.npz", points=task.points, triangles=task.triangles)
                worker.run(["heat", "0", "surface.npz", "heat.npz"], cancelled)
            else:
                save_heat(work / "heat.npz", task.known)
            worker.run(["show", "0", "heat.npz", "places.npz", "shown.npy"], cancelled)
        return Painting(load_heat(work / "heat.npz"), numpy.load(work / "shown.npy"))
    finally:
        shutil.rmtree(work, ignore_errors=True)


def save_heat(path: Path, heat: Heat) -> None:
    numpy.savez(path, points=heat.points, triangles=heat.triangles, levels=heat.levels)


def load_heat(path: Path) -> Heat:
    with numpy.load(path) as saved:
        return Heat(saved["points"], saved["triangles"], saved["levels"])
