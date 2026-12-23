# The heavy geometry of a retopology, run by a second Blender in the background so the user's own
# never freezes. With mirror planes only the part beside them is made, and `fit` adds its
# reflections. Arguments: the step, the number of quads and the files.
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


def _tuning(surface: Mapping[str, numpy.ndarray]) -> object:
    return _module("core.tuning").Tuning(*surface["tuning"].tolist())


def prepare(target_quads: int, surface: str, output: str, source: str = "") -> None:
    # The lighter copy the heat map was read from is as good a source, when there is one.
    with numpy.load(surface) as original, numpy.load(source or surface) as given:
        points, triangles = _service("surface_prep").prepare_surface(
            given["points"],
            given["triangles"],
            target_quads,
            bpy.data.scenes[0],
            largest_hole=_module("core.tuning").largest_hole(_tuning(original).holes),
        )
        points, triangles = _service("surface_mirror").cut(points, triangles, _planes(original))
    numpy.savez(output, points=points, triangles=triangles)


def design(
    target_quads: int, surface: str, lighter: str, rebuilt: str, output: str, *heat: str
) -> None:
    with numpy.load(surface) as original, numpy.load(rebuilt) as base:
        points, triangles, planes = base["points"], base["triangles"], _planes(original)
        sizes = _sizes(base, original, *heat) if heat else None
        drawn, tuning = _drawn(original), _tuning(original)
    with numpy.load(lighter) as mesh:
        detailed = _service("surface_topology").Surface.of(mesh["points"], mesh["triangles"])
    flow = _service("surface_flow").design_flow(
        points,
        triangles,
        target_quads,
        planes,
        sizes,
        detailed=detailed,
        drawn=drawn,
        tuning=tuning,
    )
    numpy.savez(
        output,
        points=flow.points,
        sharp=flow.sharp,
        directions=flow.directions,
        sizes=flow.sizes,
    )


def release(_target_quads: int, surface: str, traced: str, flow: str) -> None:
    # Writes over the flow.
    surface_of = _service("surface_topology").Surface.of
    with numpy.load(flow) as saved:
        designed = dict(saved)
    with numpy.load(surface) as base, numpy.load(traced) as mesh:
        whole = surface_of(designed["points"], base["triangles"])
        designed["sharp"] = _service("surface_gaps").released_sides(
            whole,
            designed["sharp"],
            surface_of(mesh["points"], mesh["triangles"]),
        )
    numpy.savez(flow, **designed)


def creases(target_quads: int, surface: str, lighter: str, output: str) -> None:
    steps = _module("core.tuning").CREASE_STEPS
    with numpy.load(surface) as original, numpy.load(lighter) as base:
        points, triangles, planes = base["points"], base["triangles"], _planes(original)
    part = _service("surface_topology").Surface.of(points, triangles)
    found = _service("surface_flow").part_creases(
        part,
        planes,
        _module("core.quads").quad_size(float(part.areas.sum()), target_quads),
        [step / steps for step in range(steps + 1)],
    )
    lines = [line for step in found for line in step]
    numpy.savez(
        output,
        points=numpy.concatenate([numpy.zeros((0, 3)), *(line.points for line in lines)]),
        ends=numpy.cumsum([len(line.points) for line in lines], dtype=int),
        in_step=numpy.array([len(step) for step in found]),
    )


def _drawn(original: Mapping[str, numpy.ndarray]) -> list:
    if "line_ends" not in original:
        return []
    line = _service("polylines").Line
    parts = numpy.split(original["line_points"], original["line_ends"][:-1])
    return [
        line(points, bool(closed))
        for points, closed in zip(parts, original["line_closed"], strict=True)
    ]


def _sizes(
    base: Mapping[str, numpy.ndarray],
    original: Mapping[str, numpy.ndarray],
    heat: str,
    detail: str,
    relief: str,
) -> numpy.ndarray:
    service = _service("surface_heat")
    points = base["points"]
    facing = service.facing_of(_service("surface_topology").Surface.of(points, base["triangles"]))
    levels = service.on_places(_heat_map(heat), points, facing)
    paint = _paint(original, points, facing)
    return service.quad_sizes(levels, float(detail), float(relief), paint)


def _paint(
    original: Mapping[str, numpy.ndarray], places: numpy.ndarray, facing: numpy.ndarray
) -> numpy.ndarray | None:
    if "paint" not in original:
        return None
    painted = (original[name] for name in ("points", "facing", "paint"))
    return _service("heat_paint").sampled_paint(*painted, places, facing)


def _heat_map(path: str) -> object:
    with numpy.load(path) as saved:
        return _service("surface_heat").HeatMap(
            saved["points"], saved["triangles"], saved["levels"]
        )


def heat(_target_quads: int, surface: str, output: str) -> None:
    with numpy.load(surface) as given:
        found = _service("surface_heat").heat_map(
            given["points"], given["triangles"], bpy.data.scenes[0]
        )
    numpy.savez(output, points=found.points, triangles=found.triangles, levels=found.levels)


def show(_target_quads: int, heat_map: str, places: str, output: str) -> None:
    with numpy.load(places) as given:
        shown = _service("surface_heat").on_places(
            _heat_map(heat_map), given["places"], given["facing"]
        )
    numpy.save(output, shown.astype(numpy.float32))


def fit(target_quads: int, given: str, rebuilt: str, quads: str, output: str) -> None:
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
        points, faces = mirror.joined(points, placed["quads"], seam)
        seam = mirror.Seam.of(surface.points, surface.triangles, planes)
        whole = topology.Surface.of(*mirror.joined(surface.points, surface.triangles, seam))
        points, faces = _service("surface_gaps").filled(points, faces, whole)
        rounds = _module("core.tuning").smoothing_rounds(_tuning(original).smooth)
        points = _service("surface_smooth").smoothed_quads(points, faces, rounds)
        points, faces = service.without_crumbs(points, faces)
        # What was painted stays on the new mesh, to be seen and changed there too.
        paint = _paint(original, points, service.quad_vertex_normals(points, faces))
    painted = {} if paint is None else {"paint": paint}
    numpy.savez(output, points=points, quads=faces, **painted)


STEPS = {
    "prepare": prepare,
    "creases": creases,
    "design": design,
    "release": release,
    "fit": fit,
    "heat": heat,
    "show": show,
}


def main(arguments: list[str]) -> None:
    step, target_quads, *files = arguments
    STEPS[step](int(target_quads), *files)


if __name__ == "__main__":
    try:
        main(sys.argv[sys.argv.index("--") + 1 :])
    except ValueError as error:
        # Alone in the log, where the add-on reads what to tell the user.
        sys.exit(str(error))
