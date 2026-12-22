# The heavy geometry of a retopology, run by a second Blender in the background so the user's own
# never freezes: `prepare` thins the mesh for the engine, `design` draws the flow the quads follow
# and `fit` lays the quads on the original. Arguments: the step, the number of quads, the files it
# reads and the file it writes.
import importlib
import sys
from pathlib import Path

import bpy
import numpy

ADDON = Path(__file__).resolve().parent


def _service(name: str) -> object:
    # The add-on is a package inside a folder this Blender knows nothing about.
    if str(ADDON.parent) not in sys.path:
        sys.path.append(str(ADDON.parent))
    return importlib.import_module(f"{ADDON.name}.services.{name}")


def prepare(target_quads: int, surface: Path, output: Path) -> None:
    prepare_surface = _service("surface_prep").prepare_surface
    with numpy.load(surface) as given:
        points, triangles = prepare_surface(
            given["points"], given["triangles"], target_quads, bpy.data.scenes[0]
        )
    numpy.savez(output, points=points, triangles=triangles)


def design(target_quads: int, surface: Path, output: Path) -> None:
    with numpy.load(surface) as given:
        flow = _service("surface_flow").design_flow(
            given["points"], given["triangles"], target_quads
        )
    numpy.savez(output, points=flow.points, sharp=flow.sharp, directions=flow.directions)


def fit(target_quads: int, surface: Path, rebuilt: Path, quads: Path, output: Path) -> None:
    service, flow = _service("surface_fit"), _service("surface_flow")
    triangle_tree = _service("surface_topology").triangle_tree
    with numpy.load(surface) as original, numpy.load(rebuilt) as base, numpy.load(quads) as placed:
        facing = service.quad_vertex_normals(placed["points"], placed["quads"])
        points = flow.carried_back(
            placed["points"], facing, base["points"], base["triangles"], target_quads
        )
        tree = triangle_tree(original["points"], original["triangles"])
        points = service.fit_quads(points, placed["quads"], tree)
        points, faces = service.without_crumbs(points, placed["quads"])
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
