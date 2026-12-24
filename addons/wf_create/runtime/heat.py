# The heat map of a mesh, read by a background Blender: where it asks for small quads and where for
# large ones.
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy

from .files import Cancelled
from .quad_engine import run_step

_WORKER = Path(__file__).resolve().parents[1] / "geometry_worker.py"


@dataclass(frozen=True)
class Heat:
    # A lighter copy of the mesh and, for each of its points, how hot it is at each relief.
    points: numpy.ndarray
    triangles: numpy.ndarray
    levels: numpy.ndarray


@dataclass(frozen=True)
class Strokes:
    # What was painted over the map on each point of the mesh, and which way the point faces.
    facing: numpy.ndarray
    paint: numpy.ndarray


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
        if task.known is None:
            numpy.savez(work / "surface.npz", points=task.points, triangles=task.triangles)
            run_worker(task.blender, ["heat", "0", "surface.npz", "heat.npz"], work, cancelled)
        else:
            save_heat(work / "heat.npz", task.known)
        numpy.savez(work / "places.npz", places=task.places, facing=task.facing)
        arguments = ["show", "0", "heat.npz", "places.npz", "shown.npy"]
        run_worker(task.blender, arguments, work, cancelled)
        return Painting(load_heat(work / "heat.npz"), numpy.load(work / "shown.npy"))
    finally:
        shutil.rmtree(work, ignore_errors=True)


def run_worker(
    blender: Sequence[str], arguments: Sequence[str], work: Path, cancelled: Cancelled
) -> None:
    # The vectors are short: sharing them between threads takes longer than the sums.
    one_thread = {"OPENBLAS_NUM_THREADS": "1"}
    run_step([*blender, str(_WORKER), "--", *arguments], work, cancelled, one_thread)


def save_heat(path: Path, heat: Heat) -> None:
    numpy.savez(path, points=heat.points, triangles=heat.triangles, levels=heat.levels)


def load_heat(path: Path) -> Heat:
    with numpy.load(path) as saved:
        return Heat(saved["points"], saved["triangles"], saved["levels"])
