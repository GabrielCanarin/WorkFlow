# The steps of a retopology that need the geometry of Blender. Each reads its files, does its work
# and writes a file for the next one. With mirror planes only the part beside them is made, and
# `fit` adds its reflections.
from collections.abc import Callable

import bpy
import numpy
from mathutils.bvhtree import BVHTree

from ..core.mirror import Plane
from ..core.quads import input_triangles, laid_quads, plain_triangles
from .corner_steps import CORNER_STEPS, READ_IN
from .step_files import Saved, loaded, paint_on
from .step_meshes import drawn_lines, planes_of, side_of, whole_mesh, written
from .surface_clean import cleaned, with_grooves, with_shallow_notches
from .surface_coarse import coarsened
from .surface_corners import strong_corners
from .surface_fit import fit_quads, split_like
from .surface_flow import Asked, carried_back, design_flow, row_edges, sizes_at
from .surface_gaps import released_sides
from .surface_heat import HeatMap, facing_of, heat_map, on_places, quad_sizes
from .surface_mend import mended
from .surface_mirror import Seam, cut
from .surface_needs import quads_beside, quads_needed
from .surface_prep import prepare_surface, reduced
from .surface_relief import without_relief
from .surface_rims import rims_of
from .surface_seal import is_shredded
from .surface_topology import Surface, quad_vertex_normals, triangle_tree
from .twin_steps import TWIN_STEPS

# In quads: what is kept past a mirror while the mesh is thinned, which wears its open borders.
_SPARE = 4.0


def clean(dense_quads: int, surface: str, output: str) -> None:
    original, scene = loaded(surface), bpy.data.scenes[0]
    whole = original["points"], original["triangles"]
    quad = side_of(whole, dense_quads)
    if is_shredded(*whole):
        whole = mended(*whole, quad, scene)
    points, triangles = cleaned(*whole, quad, scene)
    points, triangles = reduced(points, triangles, plain_triangles(dense_quads), scene)
    plain = without_relief(Surface.of(points, triangles), quad).points
    detailed = with_grooves(points, triangles, triangle_tree(*whole), quad)
    detailed = with_shallow_notches(detailed, Surface.of(plain, triangles), quad)
    numpy.savez(
        output, points=plain, triangles=triangles, detailed=detailed, planes=original["planes"]
    )


def prepare(dense_quads: int, surface: str, output: str) -> None:
    given = loaded(surface)
    whole, planes = (given["points"], given["triangles"]), planes_of(given)
    quad = side_of(whole, dense_quads)
    part = cut(*whole, [plane.with_spare(_SPARE * quad) for plane in planes])
    limit = round(input_triangles(dense_quads) * len(part[1]) / len(whole[1]))
    points, triangles = prepare_surface(*part, quad, bpy.data.scenes[0], limit=limit)
    points, triangles = cut(points, triangles, planes)
    numpy.savez(output, points=points, triangles=triangles)


def heat(_dense_quads: int, surface: str, output: str) -> None:
    given = loaded(surface)
    # The relief counts here: it is what the user asks quads for.
    points = given["detailed" if "detailed" in given else "points"]
    found = heat_map(points, given["triangles"], bpy.data.scenes[0])
    numpy.savez(output, points=found.points, triangles=found.triangles, levels=found.levels)


def show(_dense_quads: int, heat_file: str, places: str, output: str) -> None:
    given = loaded(places)
    shown = on_places(_heat_map(heat_file), given["places"], given["facing"])
    numpy.save(output, shown.astype(numpy.float32))


def design(  # noqa: PLR0913, PLR0917 - the numbers of quads and the files
    dense_quads: int,
    target_quads: str,
    surface: str,
    clean: str,
    rebuilt: str,
    output: str,
    *heat: str,
) -> None:
    original, whole, base = map(loaded, (surface, clean, rebuilt))
    points, triangles, planes = base["points"], base["triangles"], planes_of(original)
    # A ring a few quads wide becomes loops at the end: held in the flow, it would only turn the
    # rows around it.
    _, drawn = drawn_lines(original, planes, side_of((points, triangles), dense_quads))
    # 0 for as many as the shape needs.
    asked = int(target_quads)
    target = asked or quads_needed(
        points, triangles, dense_quads, Seam.of(points, triangles, planes)
    )
    sizes = _sizes(base, original, *heat) if heat else None
    shape = Surface.of(whole["detailed"], whole["triangles"])
    read_in = side_of((shape.points, shape.triangles), READ_IN)
    # The parts are told by the corners of the plain shape: a shallow seam does not divide it.
    lines = Asked(
        drawn=drawn,
        rims=rims_of(shape, read_in),
        corners=strong_corners(Surface.of(whole["points"], whole["triangles"]), read_in),
    )
    laid = laid_quads(dense_quads, target)
    flow = design_flow(
        points, triangles, laid, target, planes, sizes=sizes, lines=lines, read_in=dense_quads
    )
    if not asked:
        target = quads_beside(flow.points, triangles, flow.near, dense_quads, target)
    numpy.savez(output, target_quads=target, laid=laid, **vars(flow))


def release(_dense_quads: int, traced: str, flow: str) -> None:
    # Writes over the flow.
    designed, mesh = loaded(flow), loaded(traced)
    designed["sharp"] = released_sides(
        Surface.of(designed["points"], designed["triangles"]),
        designed["sharp"],
        Surface.of(mesh["points"], mesh["triangles"]),
    )
    numpy.savez(flow, **designed)


def fit(  # noqa: PLR0913, PLR0917 - the number of quads and the files
    _dense_quads: int, given: str, clean: str, flow: str, quads: str, output: str, share: str = "1"
) -> None:
    # Only a share of the quads the flow was designed for when others are added later.
    original, whole, base, placed = map(loaded, (given, clean, flow, quads))
    base["target_quads"] = numpy.round(base["target_quads"] * float(share))
    laid = int(base["laid"])
    planes = planes_of(original)
    walls = triangle_tree(*cut(whole["points"], whole["triangles"], planes))
    points, faces, seam = _fewer_quads(laid, base, placed, planes, walls)
    side = side_of((base["firm"], base["triangles"]), laid)
    small, _ = drawn_lines(original, planes, side)
    mesh = whole_mesh((points, faces), seam, whole, small, walls)
    written(original, base, mesh, output)


STEPS: dict[str, Callable[..., None]] = {
    step.__name__: step
    for step in (clean, prepare, heat, show, design, release, fit, *CORNER_STEPS, *TWIN_STEPS)
}


def _fewer_quads(
    dense_quads: int, flow: Saved, placed: Saved, planes: list[Plane], walls: BVHTree
) -> tuple[numpy.ndarray, numpy.ndarray, Seam]:
    # The quads of the engine back on the surface they were laid out for, and only those the shape
    # needs.
    laid_out, faces = placed["points"], placed["quads"]
    surface = Surface.of(flow["firm"], flow["triangles"])
    facing = quad_vertex_normals(laid_out, faces)
    points = carried_back(laid_out, facing, surface, flow["soft"], dense_quads)
    seam = Seam.of(laid_out, faces, planes)
    points = fit_quads(points, faces, walls, seam.hold)
    points, faces, seam = coarsened(
        points,
        faces,
        int(flow["target_quads"]),
        seam,
        surface=walls,
        sizes=sizes_at(points, facing, surface, flow["sizes"], dense_quads),
        rows=numpy.concatenate(
            [
                row_edges(laid_out, faces, flow[lines], flow[ways])
                for lines, ways in (("rows", "row_ways"), ("rims", "rim_ways"))
            ]
        ),
    )
    return points, split_like(points, faces, walls), seam


def _sizes(base: Saved, original: Saved, heat: str, detail: str, relief: str) -> numpy.ndarray:
    points = base["points"]
    facing = facing_of(Surface.of(points, base["triangles"]))
    levels = on_places(_heat_map(heat), points, facing)
    return quad_sizes(levels, float(detail), float(relief), paint_on(original, points, facing))


def _heat_map(path: str) -> HeatMap:
    saved = loaded(path)
    return HeatMap(saved["points"], saved["triangles"], saved["levels"])
