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
# In quads: what is kept past a mirror while the mesh is thinned, which wears its open borders.
_SPARE = 4.0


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


def prepare(target_quads: int, surface: str, output: str) -> None:
    quads, topology = _module("core.quads"), _service("surface_topology")
    mirror, runtime = _service("surface_mirror"), _module("runtime.retopology")
    with numpy.load(surface) as original:
        planes, holes = _planes(original), _tuning(original).holes
        whole = original["points"], original["triangles"]
    _, areas = topology.face_normals(*whole)
    quad = quads.quad_size(float(areas.sum()), target_quads)
    mesh = mirror.cut(*whole, [plane.with_spare(_SPARE * quad) for plane in planes])
    share = len(mesh[1]) / len(whole[1])
    parts = []
    # The creases are found on a finer one than the engine rebuilds, thinned from the first.
    for limit in (quads.crease_triangles(target_quads), quads.input_triangles(target_quads)):
        mesh = _service("surface_prep").prepare_surface(
            *mesh,
            quad,
            bpy.data.scenes[0],
            limit=round(limit * share),
            largest_hole=_module("core.tuning").largest_hole(holes),
        )
        parts.append(mirror.cut(*mesh, planes))
    detailed, (points, triangles) = topology.Surface.of(*parts[0]), parts[1]
    quad = quads.quad_size(
        float(detailed.areas.sum()), _module("core.mirror").part_quads(target_quads, planes)
    )
    creases = _service("surface_flow").part_creases(detailed, planes, quad)
    lines = runtime.Lines.of([(line.points, line.closed) for line in creases])
    numpy.savez(
        output,
        points=points,
        triangles=triangles,
        quad=quad,
        **runtime.named_lines(creases=lines),
    )


def design(  # noqa: PLR0913, PLR0917 - the files and how sparse the creases are
    target_quads: int,
    room: str,
    surface: str,
    creases: str,
    rebuilt: str,
    output: str,
    *heat: str,
) -> None:
    # `room` is how far apart the creases have to be, in quads, or 0 to follow them all.
    with numpy.load(surface) as original, numpy.load(rebuilt) as base:
        points, triangles, planes = base["points"], base["triangles"], _planes(original)
        sizes = _sizes(base, original, *heat) if heat else None
        drawn, erased = _lines(original, "drawn"), _lines(original, "erased")
        share = _tuning(original).creases
    with numpy.load(creases) as found:
        lines, quad = _lines(found, "creases"), float(found["quad"])
    lines = lines[: _module("core.tuning").followed_creases(share, len(lines))]
    gone = _service("erased_creases").are_erased(lines, erased, planes, quad)
    lines = [line for line, is_gone in zip(lines, gone, strict=True) if not is_gone]
    if float(room):
        lines = _service("surface_lines").sparser(lines, quad, float(room))
    flow = _service("surface_flow").design_flow(
        points,
        triangles,
        target_quads,
        planes,
        sizes,
        creases=lines,
        drawn=drawn,
    )
    runtime = _module("runtime.retopology")
    corners = runtime.Lines.of([(line.points, line.closed) for line in lines])
    numpy.savez(output, **vars(flow), **runtime.named_lines(corners=corners))


def release(_target_quads: int, traced: str, flow: str) -> None:
    # Writes over the flow.
    surface_of = _service("surface_topology").Surface.of
    with numpy.load(flow) as saved:
        designed = dict(saved)
    with numpy.load(traced) as mesh:
        whole = surface_of(designed["points"], designed["triangles"])
        designed["sharp"] = _service("surface_gaps").released_sides(
            whole,
            designed["sharp"],
            surface_of(mesh["points"], mesh["triangles"]),
        )
    numpy.savez(flow, **designed)


def _lines(saved: Mapping[str, numpy.ndarray], name: str) -> list:
    line, found = _service("polylines").Line, _module("runtime.retopology").saved_lines(saved, name)
    return [line(points, closed) for points, closed in found.each()]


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


def fit(target_quads: int, given: str, flow: str, quads: str, output: str) -> None:
    service, carrier = _service("surface_fit"), _service("surface_flow")
    mirror, topology = _service("surface_mirror"), _service("surface_topology")
    with numpy.load(given) as original, numpy.load(flow) as base, numpy.load(quads) as placed:
        planes = _planes(original)
        surface = topology.Surface.of(base["firm"], base["triangles"])
        facing = service.quad_vertex_normals(placed["points"], placed["quads"])
        points = carrier.carried_back(placed["points"], facing, surface, base["soft"], target_quads)
        part = mirror.cut(original["points"], original["triangles"], planes)
        seam = mirror.Seam.of(placed["points"], placed["quads"], planes)
        quad = _module("core.quads").quad_size(float(surface.areas.sum()), target_quads)
        corners = _service("surface_corners").Corners.of(_lines(base, "corners"), quad)
        tree = topology.triangle_tree(*part)
        points = service.fit_quads(
            points,
            placed["quads"],
            tree,
            seam.hold,
            corners,
        )
        faces = service.split_like(points, placed["quads"], tree)
        points, faces = mirror.joined(points, faces, seam)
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
