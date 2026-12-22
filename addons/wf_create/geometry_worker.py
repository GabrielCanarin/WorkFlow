# The heavy geometry of a retopology, run by a second Blender in the background so the user's own
# never freezes: `prepare` thins the mesh for the engine, `design` draws the flow the quads follow
# and `fit` lays the quads on the original. With mirror planes only the part beside them is made and
# `fit` adds its reflections. Arguments: the step, the number of quads, the files it reads and the
# file it writes.
import importlib
import sys
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType

import bpy
import numpy

ADDON = Path(__file__).resolve().parent


def _module(name: str) -> ModuleType:
    # The add-on is a package inside a folder this Blender knows nothing about.
    if str(ADDON.parent) not in sys.path:
        sys.path.append(str(ADDON.parent))
    return importlib.import_module(f"{ADDON.name}.{name}")


def _service(name: str) -> ModuleType:
    return _module(f"services.{name}")


def _planes(surface: Mapping[str, numpy.ndarray]) -> list:
    plane = _module("core.mirror").Plane
    return [plane(int(axis), place, int(side)) for axis, place, side in surface["planes"].tolist()]


def prepare(target_quads: int, surface: Path, output: Path) -> None:
    prepare_surface = _service("surface_prep").prepare_surface
    with numpy.load(surface) as given:
        points, triangles = prepare_surface(
            given["points"], given["triangles"], target_quads, bpy.data.scenes[0]
        )
        points, triangles = _service("surface_mirror").cut(points, triangles, _planes(given))
    numpy.savez(output, points=points, triangles=triangles)


def design(target_quads: int, surface: Path, rebuilt: Path, output: Path) -> None:
    with numpy.load(surface) as original, numpy.load(rebuilt) as base:
        flow = _service("surface_flow").design_flow(
            base["points"], base["triangles"], target_quads, _planes(original)
        )
    numpy.savez(output, points=flow.points, sharp=flow.sharp, directions=flow.directions)


def fit(target_quads: int, given: Path, rebuilt: Path, quads: Path, output: Path) -> None:
    service, flow = _service("surface_fit"), _service("surface_flow")
    mirror, topology = _service("surface_mirror"), _service("surface_topology")
    with numpy.load(given) as original, numpy.load(rebuilt) as base, numpy.load(quads) as placed:
        planes = _planes(original)
        surface = topology.Surface.of(base["points"], base["triangles"])
        facing = service.quad_vertex_normals(placed["points"], placed["quads"])
        points = flow.carried_back(placed["points"], facing, surface, target_quads, planes)
        part = mirror.cut(original["points"], original["triangles"], planes)
        seam = mirror.Seam.of(placed["points"], placed["quads"], planes)
        points = service.fit_quads(
            points, placed["quads"], topology.triangle_tree(*part), seam.hold
        )
        points, faces = service.without_crumbs(*mirror.joined(points, placed["quads"], seam))
    numpy.savez(output, points=points, quads=faces)


STEPS = {"prepare": prepare, "design": design, "fit": fit}


def main(arguments: list[str]) -> None:
    step, target_quads, *files = arguments
    STEPS[step](int(target_quads), *map(Path, files))


if __name__ == "__main__":
    try:
        main(sys.argv[sys.argv.index("--") + 1 :])
    except ValueError as error:
        # Alone in the log, where the add-on reads what to tell the user.
        sys.exit(str(error))
