# The steps of a retopology that need the geometry of Blender. Each reads its files, does its work
# and writes a file for the next one. With mirror planes only the part beside them is made, and
# `fit` adds its reflections.
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import bpy
import numpy
from mathutils.bvhtree import BVHTree

from ..core.mirror import Plane, part_quads
from ..core.quads import input_triangles, plain_triangles, quad_size
from .heat_paint import sampled_paint
from .polylines import Line
from .surface_clean import cleaned
from .surface_coarse import coarsened
from .surface_corners import nearness, strong_corners
from .surface_drawn import drawn_on_part, on_part, on_the_side, small_rings
from .surface_fit import fit_quads, split_like, without_crumbs
from .surface_flow import carried_back, design_flow, drawn_rows, row_edges, sizes_at
from .surface_gaps import filled, released_sides
from .surface_heat import HeatMap, facing_of, heat_map, on_places, quad_sizes
from .surface_loops import with_loops, with_mirrored_loops
from .surface_mirror import Seam, cut, joined
from .surface_needs import quads_beside, quads_needed
from .surface_prep import prepare_surface, reduced
from .surface_relief import with_relief, without_relief
from .surface_settle import settled
from .surface_smooth import smoothed_quads
from .surface_topology import Surface, face_normals, quad_vertex_normals, triangle_tree

# What a file holds, by name.
Saved = Mapping[str, numpy.ndarray]
# The points of a mesh and its faces.
Mesh = tuple[numpy.ndarray, numpy.ndarray]

# In quads: what is kept past a mirror while the mesh is thinned, which wears its open borders.
_SPARE = 4.0
# The strong corners are read in the side of a quad of so many over the whole mesh, however many
# are asked for. Up to so many of them away the plain shape keeps the relief, and from the second
# on it has none.
_CORNER_QUADS = 12_000
_RELIEF_KEPT, _RELIEF_GONE = 1.0, 2.2
# The quads that stay are this much smaller on a corner, less and less until so far from it.
_AT_CORNERS, _ON_CORNER, _OFF_CORNER = 0.7, 0.5, 2.5


def clean(dense_quads: int, surface: str, output: str) -> None:
    original, scene = _loaded(surface), bpy.data.scenes[0]
    whole = original["points"], original["triangles"]
    quad = _side_of(whole, dense_quads)
    points, triangles = cleaned(*whole, quad, scene)
    points, triangles = reduced(points, triangles, plain_triangles(dense_quads), scene)
    shape = Surface.of(points, triangles)
    plain = without_relief(shape, quad).points
    # The steps and edges of the shape are not relief: the quads have to see them.
    side = _side_of((points, triangles), _CORNER_QUADS)
    corners = strong_corners(shape, side)
    share = nearness(points, corners, side, _RELIEF_KEPT, _RELIEF_GONE)[:, None]
    numpy.savez(
        output,
        points=plain + share * (points - plain),
        triangles=triangles,
        detailed=points,
        planes=original["planes"],
        **_saved_lines("corner", corners),
    )


def prepare(dense_quads: int, surface: str, output: str) -> None:
    given = _loaded(surface)
    whole, planes = (given["points"], given["triangles"]), _planes(given)
    quad = _side_of(whole, dense_quads)
    part = cut(*whole, [plane.with_spare(_SPARE * quad) for plane in planes])
    limit = round(input_triangles(dense_quads) * len(part[1]) / len(whole[1]))
    points, triangles = prepare_surface(*part, quad, bpy.data.scenes[0], limit=limit)
    points, triangles = cut(points, triangles, planes)
    numpy.savez(output, points=points, triangles=triangles)


def heat(_dense_quads: int, surface: str, output: str) -> None:
    given = _loaded(surface)
    # The relief counts here: it is what the user asks quads for.
    points = given["detailed" if "detailed" in given else "points"]
    found = heat_map(points, given["triangles"], bpy.data.scenes[0])
    numpy.savez(output, points=found.points, triangles=found.triangles, levels=found.levels)


def show(_dense_quads: int, heat_file: str, places: str, output: str) -> None:
    given = _loaded(places)
    shown = on_places(_heat_map(heat_file), given["places"], given["facing"])
    numpy.save(output, shown.astype(numpy.float32))


def design(
    dense_quads: int, target_quads: str, surface: str, rebuilt: str, output: str, *heat: str
) -> None:
    original, base = _loaded(surface), _loaded(rebuilt)
    points, triangles, planes = base["points"], base["triangles"], _planes(original)
    # A ring a few quads wide becomes loops at the end: held in the flow, it would only turn the
    # rows around it.
    _, drawn = _drawn_lines(original, planes, _side_of((points, triangles), dense_quads))
    # 0 for as many as the shape needs.
    asked = int(target_quads)
    target = asked or quads_needed(
        points, triangles, dense_quads, Seam.of(points, triangles, planes)
    )
    sizes = _sizes(base, original, *heat) if heat else None
    flow = design_flow(points, triangles, dense_quads, target, planes, sizes=sizes, drawn=drawn)
    if not asked:
        target = quads_beside(flow.points, triangles, flow.near, dense_quads, target)
    numpy.savez(output, target_quads=target, **vars(flow))


def release(_dense_quads: int, traced: str, flow: str) -> None:
    # Writes over the flow.
    designed, mesh = _loaded(flow), _loaded(traced)
    designed["sharp"] = released_sides(
        Surface.of(designed["points"], designed["triangles"]),
        designed["sharp"],
        Surface.of(mesh["points"], mesh["triangles"]),
    )
    numpy.savez(flow, **designed)


def fit(  # noqa: PLR0913, PLR0917 - the number of quads and the files
    dense_quads: int, given: str, clean: str, flow: str, quads: str, output: str
) -> None:
    original, whole, base, placed = map(_loaded, (given, clean, flow, quads))
    planes = _planes(original)
    walls = triangle_tree(*cut(whole["points"], whole["triangles"], planes))
    corner_side = _corner_side((base["firm"], base["triangles"]), planes)
    side = _side_of((base["firm"], base["triangles"]), dense_quads)
    small, drawn = _drawn_lines(original, planes, side)
    seats = _Seats(
        on_part(_lines(whole, "corner"), planes, corner_side),
        corner_side,
        [_laid_on(walls, line) for line in drawn_rows(drawn_on_part(drawn, planes), side)],
    )
    points, faces, seam = _fewer_quads(dense_quads, base, placed, planes, walls, seats)
    points, faces = _whole((points, faces), seam, whole, small, walls)
    points, faces = filled(points, faces, _whole_surface(base, planes))
    points = smoothed_quads(points, faces, float(original["smooth"]))
    points, faces = without_crumbs(points, faces)
    # What was painted stays on the new mesh, to be seen and changed there too.
    paint = _paint(original, points, quad_vertex_normals(points, faces))
    painted = {} if paint is None else {"paint": paint}
    numpy.savez(output, points=points, quads=faces, **painted)


STEPS: dict[str, Callable[..., None]] = {
    step.__name__: step for step in (clean, prepare, heat, show, design, release, fit)
}


@dataclass(frozen=True)
class _Seats:
    # The lines of the part that is made where a row belongs: the corners, with the side of the
    # quads they were read with, and what the user drew.
    corners: list[Line]
    side: float
    drawn: list[Line]

    def smaller_beside(
        self, points: numpy.ndarray, sizes: numpy.ndarray | None
    ) -> numpy.ndarray | None:
        if not self.corners:
            return sizes
        near = nearness(points, self.corners, self.side, _ON_CORNER, _OFF_CORNER)
        smaller = _AT_CORNERS**near
        # As many quads as before in all: the others grow for it.
        smaller *= numpy.mean(smaller**-4.0) ** 0.25
        return smaller if sizes is None else sizes * smaller


def _fewer_quads(  # noqa: PLR0913, PLR0917 - the flow, its quads and what they lie on
    dense_quads: int,
    flow: Saved,
    placed: Saved,
    planes: list[Plane],
    walls: BVHTree,
    seats: _Seats,
) -> tuple[numpy.ndarray, numpy.ndarray, Seam]:
    # The quads of the engine back on the surface they were laid out for, and only those the shape
    # needs.
    laid_out, faces = placed["points"], placed["quads"]
    surface = Surface.of(flow["firm"], flow["triangles"])
    facing = quad_vertex_normals(laid_out, faces)
    points = carried_back(laid_out, facing, surface, flow["soft"], dense_quads)
    seam = Seam.of(laid_out, faces, planes)
    points = fit_quads(points, faces, walls, seam.hold)
    sizes = sizes_at(points, facing, surface, flow["sizes"], dense_quads)
    sizes = seats.smaller_beside(points, sizes)
    # Seated already, the rows on the corners are the last ones to go.
    points = settled(points, faces, seats.corners, walls, seam.hold, seats.drawn, close=1.0)
    points, faces, seam = coarsened(
        points,
        faces,
        int(flow["target_quads"]),
        seam,
        surface=walls,
        sizes=sizes,
        rows=row_edges(laid_out, faces, flow["rows"], flow["row_ways"]),
    )
    points = settled(points, faces, seats.corners, walls, seam.hold, seats.drawn)
    return points, split_like(points, faces, walls), seam


def _whole(mesh: Mesh, seam: Seam, clean: Saved, rings: list[Line], walls: BVHTree) -> Mesh:
    # The part with loops inside the small rings the user drew, and its reflections. The quads were
    # laid out on the plain shape, and those that are left follow the real one.
    planes = seam.planes
    apart, crossing = on_the_side(rings, planes)
    points, faces, missed = with_loops(*mesh, apart, walls)
    seam = seam.reaching(len(points))
    points = with_relief(points, clean["points"], clean["triangles"], clean["detailed"])
    points, faces = joined(seam.hold(points), faces, seam)
    if planes and (missed or crossing):
        # Those that need the quads on both sides of the mirror.
        both = triangle_tree(clean["detailed"], clean["triangles"])
        points, faces = with_mirrored_loops(points, faces, missed + crossing, planes, both)
    return points, faces


def _laid_on(walls: BVHTree, line: Line) -> Line:
    places = [walls.find_nearest(place)[0] for place in line.points.tolist()]
    return Line(numpy.array(places), line.closed)


def _whole_surface(flow: Saved, planes: list[Plane]) -> Surface:
    points, triangles = flow["firm"], flow["triangles"]
    return Surface.of(*joined(points, triangles, Seam.of(points, triangles, planes)))


def _planes(surface: Saved) -> list[Plane]:
    return [Plane(int(axis), place, int(side)) for axis, place, side in surface["planes"].tolist()]


def _side_of(mesh: Mesh, quads: int) -> float:
    # Of each of so many quads over the whole mesh.
    _, areas = face_normals(*mesh)
    return quad_size(float(areas.sum()), quads)


def _corner_side(part: Mesh, planes: list[Plane]) -> float:
    return _side_of(part, part_quads(_CORNER_QUADS, planes))


def _saved_lines(name: str, lines: list[Line]) -> Saved:
    return {
        f"{name}_points": numpy.concatenate(
            [numpy.empty((0, 3)), *(line.points for line in lines)]
        ),
        f"{name}_ends": numpy.cumsum([len(line.points) for line in lines], dtype=numpy.int64),
        f"{name}_closed": numpy.array([line.closed for line in lines], dtype=bool),
    }


def _lines(saved: Saved, name: str) -> list[Line]:
    ends = saved.get(f"{name}_ends", ())
    if not len(ends):
        return []
    parts = numpy.split(saved[f"{name}_points"], ends[:-1])
    return [
        Line(points, bool(closed))
        for points, closed in zip(parts, saved[f"{name}_closed"], strict=True)
    ]


def _drawn_lines(
    original: Saved, planes: list[Plane], quad: float
) -> tuple[list[Line], list[Line]]:
    # The small rings the user drew around a place of a wall, and the other lines.
    drawn = _lines(original, "line")
    if not drawn:
        return [], []
    walls = triangle_tree(original["points"], original["triangles"])
    return small_rings(drawn, planes, walls, quad)


def _sizes(base: Saved, original: Saved, heat: str, detail: str, relief: str) -> numpy.ndarray:
    points = base["points"]
    facing = facing_of(Surface.of(points, base["triangles"]))
    levels = on_places(_heat_map(heat), points, facing)
    return quad_sizes(levels, float(detail), float(relief), _paint(original, points, facing))


def _paint(original: Saved, places: numpy.ndarray, facing: numpy.ndarray) -> numpy.ndarray | None:
    if "paint" not in original:
        return None
    painted = (original[name] for name in ("points", "facing", "paint"))
    return sampled_paint(*painted, places, facing)


def _heat_map(path: str) -> HeatMap:
    saved = _loaded(path)
    return HeatMap(saved["points"], saved["triangles"], saved["levels"])


def _loaded(path: str) -> dict[str, numpy.ndarray]:
    with numpy.load(path) as saved:
        return dict(saved)
