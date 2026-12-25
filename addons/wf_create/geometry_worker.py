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


def clean(target_quads: int, surface: str, output: str) -> None:
    with numpy.load(surface) as original:
        whole, planes = (original["points"], original["triangles"]), original["planes"]
    quad, scene = _quad_size(whole, target_quads), bpy.data.scenes[0]
    broad = _module("core.quads").broad_quads(target_quads)
    points, triangles = _service("surface_clean").cleaned(*whole, _quad_size(whole, broad), scene)
    limit = _module("core.quads").plain_triangles(broad)
    points, triangles = _service("surface_prep").reduced(points, triangles, limit, scene)
    surface_of = _service("surface_topology").Surface.of
    relief = _service("surface_relief")
    plain = relief.without_relief(surface_of(points, triangles), relief.PLAIN * quad).points
    numpy.savez(output, points=plain, triangles=triangles, detailed=points, planes=planes)


def _quad_size(whole: tuple[numpy.ndarray, numpy.ndarray], target_quads: int) -> float:
    _, areas = _service("surface_topology").face_normals(*whole)
    return _module("core.quads").quad_size(float(areas.sum()), target_quads)


def prepare(target_quads: int, surface: str, output: str) -> None:
    quads, mirror = _module("core.quads"), _service("surface_mirror")
    with numpy.load(surface) as given:
        whole, planes = (given["points"], given["triangles"]), _planes(given)
    quad = _quad_size(whole, target_quads)
    part = mirror.cut(*whole, [plane.with_spare(_SPARE * quad) for plane in planes])
    points, triangles = _service("surface_prep").prepare_surface(
        *part,
        quad,
        bpy.data.scenes[0],
        limit=round(quads.input_triangles(target_quads) * len(part[1]) / len(whole[1])),
    )
    points, triangles = mirror.cut(points, triangles, planes)
    numpy.savez(output, points=points, triangles=triangles)


def design(  # noqa: PLR0913, PLR0917 - the numbers of quads and the files
    dense_quads: int,
    target_quads: str,
    surface: str,
    clean: str,
    rebuilt: str,
    output: str,
    *heat: str,
) -> None:
    with numpy.load(surface) as original, numpy.load(rebuilt) as base:
        points, triangles, planes = base["points"], base["triangles"], _planes(original)
        sizes = _sizes(base, original, *heat) if heat else None
        seam = _service("surface_mirror").Seam.of(points, triangles, planes)
        # A ring a few quads wide becomes loops at the end: held in the flow, it would only turn the
        # rows around it.
        _, drawn = _lines(original, planes, _quad_size((points, triangles), dense_quads))
    needed = _service("surface_needs").quads_needed
    broad = _module("core.quads").broad_quads(dense_quads)
    target = int(target_quads) or needed(points, triangles, broad, seam)
    whole = _loaded(clean)
    shown = _shown(whole, target * 2 ** len(planes))
    flow = _service("surface_flow").design_flow(
        points,
        triangles,
        dense_quads,
        target,
        planes,
        sizes=sizes,
        drawn=drawn,
        shown=_service("surface_relief").with_relief(
            points, whole["points"], whole["triangles"], shown
        ),
    )
    if not int(target_quads):
        beside = _service("surface_needs").quads_beside
        target = beside(flow.points, triangles, flow.near, dense_quads, target)
    numpy.savez(output, target_quads=target, shown=shown, **vars(flow))


def _shown(whole: Mapping[str, numpy.ndarray], target_quads: int) -> numpy.ndarray:
    # The shape with no more relief than so many quads can show.
    relief, triangles = _service("surface_relief"), whole["triangles"]
    detailed = _service("surface_topology").Surface.of(whole["detailed"], triangles)
    quad = _quad_size((whole["points"], triangles), target_quads)
    return relief.without_relief(detailed, relief.SHOWN * quad).points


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


def _lines(original: Mapping[str, numpy.ndarray], planes: list, quad: float) -> tuple[list, list]:
    # The lines the user drew: the small rings around a place of a wall, and the others.
    if "line_ends" not in original:
        return [], []
    line = _service("polylines").Line
    parts = numpy.split(original["line_points"], original["line_ends"][:-1])
    drawn = [
        line(points, bool(closed))
        for points, closed in zip(parts, original["line_closed"], strict=True)
    ]
    tree = _service("surface_topology").triangle_tree(original["points"], original["triangles"])
    return _service("surface_drawn").small_rings(drawn, planes, tree, quad)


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
        # The relief counts here: it is what the user asks quads for.
        points = given["detailed" if "detailed" in given else "points"]
        found = _service("surface_heat").heat_map(points, given["triangles"], bpy.data.scenes[0])
    numpy.savez(output, points=found.points, triangles=found.triangles, levels=found.levels)


def show(_target_quads: int, heat_map: str, places: str, output: str) -> None:
    with numpy.load(places) as given:
        shown = _service("surface_heat").on_places(
            _heat_map(heat_map), given["places"], given["facing"]
        )
    numpy.save(output, shown.astype(numpy.float32))


def fit(  # noqa: PLR0913, PLR0917 - the number of quads and the files
    dense_quads: int, given: str, clean: str, flow: str, quads: str, output: str
) -> None:
    service, carrier = _service("surface_fit"), _service("surface_flow")
    mirror, topology = _service("surface_mirror"), _service("surface_topology")
    original, whole, base, placed = map(_loaded, (given, clean, flow, quads))
    planes = _planes(original)
    surface = topology.Surface.of(base["firm"], base["triangles"])
    facing = topology.quad_vertex_normals(placed["points"], placed["quads"])
    points = carrier.carried_back(placed["points"], facing, surface, base["soft"], dense_quads)
    tree = topology.triangle_tree(*mirror.cut(whole["points"], whole["triangles"], planes))
    seam = mirror.Seam.of(placed["points"], placed["quads"], planes)
    points = service.fit_quads(points, placed["quads"], tree, seam.hold)
    sizes = carrier.sizes_at(points, facing, surface, base["sizes"], dense_quads)
    # The quads were laid out on the plain shape. From here on they follow the one that is shown.
    both = numpy.column_stack((whole["points"], base["shown"]))
    both, part = mirror.cut(both, whole["triangles"], planes)
    shape = _service("surface_quadrics").Shape.of(points, facing, both[:, :3], part, both[:, 3:])
    detailed = whole["points"], whole["triangles"], whole["detailed"]
    points = seam.hold(_service("surface_relief").with_relief(points, *detailed))
    tree = topology.triangle_tree(*mirror.cut(whole["detailed"], whole["triangles"], planes))
    rows = carrier.row_edges(placed["points"], placed["quads"], base["rows"], base["row_ways"])
    points, faces, seam = _service("surface_coarse").coarsened(
        points,
        placed["quads"],
        int(base["target_quads"]),
        seam,
        surface=tree,
        sizes=sizes,
        rows=rows,
        shape=shape,
    )
    faces = service.split_like(points, faces, tree)
    loops, drawing = _service("surface_loops"), _service("surface_drawn")
    quad = _quad_size((surface.points, surface.triangles), dense_quads)
    small, _ = _lines(original, planes, quad)
    apart, crossing = drawing.on_the_side(small, planes)
    points, faces, missed = loops.with_loops(points, faces, apart, tree)
    points, faces = mirror.joined(points, faces, seam.reaching(len(points)))
    if planes and (missed or crossing):
        # Those that need the quads on both sides of the mirror.
        both = topology.triangle_tree(whole["detailed"], whole["triangles"])
        points, faces = loops.with_mirrored_loops(points, faces, missed + crossing, planes, both)
    seam = mirror.Seam.of(surface.points, surface.triangles, planes)
    walls = topology.Surface.of(*mirror.joined(surface.points, surface.triangles, seam))
    points, faces = _service("surface_gaps").filled(points, faces, walls)
    points = _service("surface_smooth").smoothed_quads(points, faces, float(original["smooth"]))
    points, faces = service.without_crumbs(points, faces)
    # What was painted stays on the new mesh, to be seen and changed there too.
    paint = _paint(original, points, topology.quad_vertex_normals(points, faces))
    painted = {} if paint is None else {"paint": paint}
    numpy.savez(output, points=points, quads=faces, **painted)


def _loaded(path: str) -> dict[str, numpy.ndarray]:
    with numpy.load(path) as saved:
        return dict(saved)


STEPS = {
    "clean": clean,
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
