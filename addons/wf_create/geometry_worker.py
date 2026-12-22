# The heavy geometry of a retopology, run by a second Blender in the background so the user's own
# never freezes: `prepare` thins the mesh for the engine, `fit` lays the quads on the original.
# Arguments: the step, the files it reads, the file it writes.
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


def prepare(surface: Path, limit: int, output: Path) -> None:
    prepare_surface = _service("surface_prep").prepare_surface
    with numpy.load(surface) as given:
        points, triangles = prepare_surface(
            given["points"], given["triangles"], limit, bpy.data.scenes[0]
        )
    numpy.savez(output, points=points, triangles=triangles)


def fit(surface: Path, quads: Path, output: Path) -> None:
    service = _service("surface_fit")
    with numpy.load(surface) as original, numpy.load(quads) as placed:
        tree = service.surface_tree(original["points"], original["triangles"])
        numpy.save(output, service.fit_quads(placed["points"], placed["quads"], tree))


def main(arguments: list[str]) -> None:
    step, *values = arguments
    if step == "prepare":
        surface, limit, output = values
        prepare(Path(surface), int(limit), Path(output))
    else:
        surface, quads, output = values
        fit(Path(surface), Path(quads), Path(output))


if __name__ == "__main__":
    try:
        main(sys.argv[sys.argv.index("--") + 1 :])
    except ValueError as error:
        # Alone in the log, where the add-on reads what to tell the user.
        sys.exit(str(error))
