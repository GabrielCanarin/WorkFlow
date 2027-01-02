# A mesh that the user cut into parts: every part gets quads of its own, side by side with the
# others, and then they are made to fit.
import itertools
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import bpy
import numpy

from ...core.mirror import Plane
from ...core.quads import dense_quads
from ...runtime.heat import Heat, Strokes
from ...runtime.path_run import PathTask, Stage
from ...runtime.retopology import Cuts, Drawing
from ...services.cut_carried import carried
from ...services.cut_sides import Cut, along_mirror
from ...services.polylines import Line, point_tree, reflected, resampled
from ...services.sections import Divided, Section, largest_first
from ...services.step_files import lines_of, paint_on
from ...services.surface_clean import mended
from ...services.surface_drawn import stretches
from ...services.surface_heat import facing_of, heat_map, on_places, quad_sizes
from ...services.surface_mirror import with_other_sides
from ...services.surface_needs import needed_by
from ...services.surface_prep import without_openings
from ...services.surface_topology import Surface, in_one_place
from ..alike import exactly_alike
from ..groups import all_run, groups_at_once
from ..measure import quad_side
from ..notes import Notes
from ..quad_mesh import QuadMesh, edge_uses, median_edge, put_together
from ..rows.made_mesh import without_loose
from ..seat import Seat
from ..seated import seated
from ..sound import SAME_PLACE
from .bands import Band, band_between
from .borders import Part
from .fitted import fitted
from .halves import below_mirror, kept_side_twice, parted
from .knots import without_knots
from .patches import Patch, patch_in
from .rims import without_short_edges
from .rods import rod_in

# In quads: how closely a drawn line is looked at, and how far paint reaches beside a section.
_STEP, _BESIDE = 0.25, 2.0
# In quads: edges this short are taken out of the rim of a section.
_SHORT = 0.05


Small = Part | Band | Patch


@dataclass(frozen=True)
class _Plan:
    # How many quads each section gets, and the map that says where they are small.
    counts: numpy.ndarray
    heat: Heat | None


def quads_in_parts(
    task: PathTask, folder: Path, notes: Notes
) -> tuple[QuadMesh, numpy.ndarray] | None:
    # With the number of its part for every quad. None when no cut goes through the mesh.
    notes.begin(Stage.CLEAN)
    cuts = task.cuts
    task, seat = seated(task)
    count = task.count or needed_by(
        task.points, task.triangles, dense_quads(None), bpy.data.scenes[0]
    )
    mirror = min(task.planes, key=lambda plane: plane.axis, default=None)
    task, cuts = _whole(task, _seated_cuts(cuts, seat), mirror, count, notes)
    mesh = _without_openings(task)
    # Sections that are not alike on both sides have no row of vertices on the mirror.
    alike = not any(cut.alone for cut in cuts)
    halved = [alike and along_mirror(cut, mirror, task.points) for cut in cuts]
    others = [cut for cut, half in zip(cuts, halved, strict=True) if not half]
    divided = Divided.of(*mesh, others, mirror, count)
    if divided is None and not any(halved):
        notes.add("no cut goes through")
        return None
    divided = divided or Divided.whole(*mesh, mirror)
    plan = _planned(task, divided, count)
    notes.add(f"cut into {len(divided.sections)} sections of {plan.counts.tolist()} quads")
    made = _made(task, divided, plan, folder, notes)
    over = [any(halved) and section.mirror is not None for section in divided.sections]
    if any(over) and any(cut.around for cut in cuts):
        # An outline keeps what is inside it whole, also where a cut along the mirror was before.
        over = divided.halves_in(Divided.of(*mesh, cuts, mirror, count) or divided, mirror)
    mesh, part = _put_together(made, divided, mirror, over)
    return QuadMesh(seat.back(mesh.points), mesh.quads), part


def _whole(
    task: PathTask, cuts: list[Cut], mirror: Plane | None, count: int, notes: Notes
) -> tuple[PathTask, list[Cut]]:
    # A section of a mesh in shreds has a border, and what has one is never mended.
    torn = task.points, task.triangles
    mesh = mended(*torn, quad_side(*torn, dense_quads(task.count)), bpy.data.scenes[0])
    if mesh is None:
        return task, cuts
    if mirror is not None:
        mesh = with_other_sides(*mesh, [mirror])
    cuts = carried(cuts, torn, mesh, mirror, count)
    notes.add(f"mended before it is cut, {len(cuts)} cuts are left")
    return replace(task, points=mesh[0], triangles=mesh[1]), cuts


def _without_openings(task: PathTask) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Once it is cut, nothing tells a small hole of the mesh from an opening that a cut made.
    mesh = task.points, task.triangles
    return without_openings(*mesh, quad_side(*mesh, dense_quads(task.count)))


def _seated_cuts(cuts: Cuts, seat: Seat) -> list[Cut]:
    lines = lines_of(cuts.lines.named(), "line")
    return [
        Cut(Line(seat.placed(line.points), line.closed), *kind)
        for line, kind in zip(lines, cuts.kinds.tolist(), strict=True)
    ]


def _planned(task: PathTask, divided: Divided, count: int) -> _Plan:
    # As many as the sections would have if the mesh was whole.
    surface = Surface.of(divided.points, divided.triangles)
    need, heat = surface.areas, None
    if task.detail:
        found = heat_map(task.points, task.triangles, bpy.data.scenes[0])
        facing = facing_of(surface)
        paint = None
        if task.strokes is not None:
            paint = paint_on(task.strokes.named(), surface.points, facing)
        levels = on_places(found, surface.points, facing)
        sizes = quad_sizes(levels, task.detail, task.relief, paint)
        need = need / sizes[surface.triangles].mean(axis=1) ** 2
        heat = Heat(found.points, found.triangles, found.levels)
    total = numpy.bincount(divided.own, need, len(divided.sections))
    return _Plan(numpy.maximum(numpy.round(count * total / total.sum()), 1).astype(int), heat)


def _made(
    task: PathTask, divided: Divided, plan: _Plan, folder: Path, notes: Notes
) -> dict[int, QuadMesh]:
    # The quads of every section that is not the image of another one, by its number.
    numbers = [at for at, each in enumerate(divided.sections) if each.image_of is None]
    drawn = _by_section(task.drawing, divided, plan)
    with_lines = {number for number, _ in drawn}
    small = {number: _as_small(number, divided, plan, number in with_lines) for number in numbers}
    parts = {number: part for number, part in small.items() if part is not None}
    rounds = itertools.count()
    while True:
        left = [number for number in numbers if number not in parts]
        tasks = {number: _task_of(number, task, divided, plan, drawn) for number in left}
        for number, laid in _run(tasks, folder / f"round{next(rounds)}", notes).items():
            mesh, mirror = without_knots(laid), divided.sections[number].mirror
            mesh = mesh if mirror is None else kept_side_twice(mesh, mirror)
            parts[number] = Part(mesh, median_edge(mesh), mirror)
        made = _fitted(parts, divided)
        unfilled = [number for number, mesh in made.items() if mesh is None]
        if not unfilled:
            return {
                number: _as_alike(mesh, divided.sections[number].mirror)
                for number, mesh in made.items()
            }
        notes.add(f"{len(unfilled)} small sections get rows of their own")
        for number in unfilled:
            del parts[number]


def _fitted(parts: dict[int, Small], divided: Divided) -> dict[int, QuadMesh | None]:
    numbers = sorted(parts)
    order = {number: at for at, number in enumerate(numbers)}
    seams = [
        replace(seam, parts=tuple(order[part] for part in seam.parts)) for seam in divided.seams
    ]
    walls = [divided.sections[number].walls for number in numbers]
    meshes = fitted([parts[number] for number in numbers], walls, seams)
    return dict(zip(numbers, meshes, strict=True))


def _run(tasks: dict[int, PathTask], folder: Path, notes: Notes) -> dict[int, QuadMesh]:
    if not tasks:
        return {}
    # The longest one first, so that none is left alone at the end.
    order = sorted(tasks, key=lambda number: -tasks[number].count)
    folder.mkdir()
    found = all_run([tasks[number] for number in order], folder, notes, groups_at_once())
    notes.begin(Stage.CHECK)
    return {
        number: QuadMesh(numpy.asarray(quads.points, dtype=numpy.float64), quads.faces)
        for number, quads in zip(order, found, strict=True)
    }


def _as_small(number: int, divided: Divided, plan: _Plan, is_drawn: bool) -> Small | None:
    # What is too small for rows of its own is laid between the parts around it, and what is thin
    # gets rings. is_drawn: whether the user drew lines on it.
    section = divided.sections[number]
    lines = [seam.line for seam in divided.seams if number in seam.parts]
    quad = quad_side(section.points, section.triangles, plan.counts[number])
    given = section.points, section.triangles, lines, quad, section.mirror
    band = band_between(*given)
    if band is None and section.mirror is None and not is_drawn:
        rod = rod_in(*given[:4])
        if rod is not None:
            return Part(rod, quad, None)
    return band or patch_in(*given)


def _task_of(
    number: int,
    task: PathTask,
    divided: Divided,
    plan: _Plan,
    drawn: Sequence[tuple[int, Line]],
) -> PathTask:
    section = divided.sections[number]
    lines = [(line.points, line.closed) for own, line in drawn if own == number]
    quad = quad_side(section.points, section.triangles, plan.counts[number])
    points, triangles = without_short_edges(section.points, section.triangles, _SHORT * quad)
    return replace(
        task,
        points=points,
        triangles=triangles,
        count=int(plan.counts[number]),
        planes=() if section.mirror is None else (section.mirror,),
        exact=task.exact and task.count is not None,
        strokes=_paint_near(section, task.strokes, plan.counts[number]),
        drawing=Drawing.of(lines),
        cuts=None,
        cut_out=True,
        heat=plan.heat,
    )


def _paint_near(section: Section, strokes: Strokes | None, count: int) -> Strokes | None:
    if strokes is None:
        return None
    room = _BESIDE * quad_side(section.points, section.triangles, count)
    low, high = section.points.min(axis=0) - room, section.points.max(axis=0) + room
    near = ((strokes.places >= low) & (strokes.places <= high)).all(axis=1)
    if not near.any():
        return None
    return Strokes(strokes.facing[near], strokes.paint[near], strokes.places[near])


def _by_section(drawing: Drawing | None, divided: Divided, plan: _Plan) -> list[tuple[int, Line]]:
    # Each stretch of the lines the user drew and the section it lies on.
    if drawing is None:
        return []
    surface, found = Surface.of(divided.points, divided.triangles), []
    step = _STEP * quad_side(divided.points, divided.triangles, int(plan.counts.sum()))
    walls = surface.tree()
    for line in lines_of(drawing.named(), "line"):
        even = resampled(line, step)
        own = divided.own[walls.nearest(even.points)[2]]
        for number in numpy.unique(own).tolist():
            found += [(number, part) for part in stretches(even, own == number)]
    return found


def _as_alike(mesh: QuadMesh, mirror: Plane | None) -> QuadMesh:
    mesh = without_loose(mesh)
    if mirror is None:
        return mesh
    # Both sides of a cut are alike already, and what is there fits the next part.
    away = point_tree(mesh.points).nearest(reflected(mesh.points, mirror))[1]
    return exactly_alike(mesh, mirror, away < SAME_PLACE)


def _put_together(
    made: dict[int, QuadMesh], divided: Divided, mirror: Plane | None, over: Sequence[bool]
) -> tuple[QuadMesh, numpy.ndarray]:
    # over: by section, whether it is parted along the mirror.
    meshes = [
        made[number] if section.image_of is None else _image(made[section.image_of], mirror)
        for number, section in enumerate(divided.sections)
    ]
    own = divided.parts()
    meshes = [
        parted(mesh, mirror) if both else mesh for mesh, both in zip(meshes, over, strict=True)
    ]
    part = numpy.repeat(own, [len(mesh.quads) for mesh in meshes])
    mesh = put_together(meshes)
    for one, _ in divided.together:
        mesh = _welded(mesh, part, own[one])
    if any(over):
        over = numpy.repeat(over, [len(each.quads) for each in meshes])
        part = numpy.where(over & below_mirror(mesh, mirror), part + len(meshes), part)
    return without_loose(mesh), largest_first(part, numpy.ones(len(part)))


def _image(mesh: QuadMesh, mirror: Plane) -> QuadMesh:
    return QuadMesh(reflected(mesh.points, mirror), mesh.quads[:, ::-1])


def _welded(mesh: QuadMesh, part: numpy.ndarray, number: int) -> QuadMesh:
    # Both sides of a cut inside one part have their vertices in the same places.
    edges, uses = edge_uses(mesh.quads[part == number])
    border = numpy.unique(edges[uses == 1])
    first, same = in_one_place(mesh.points[border], SAME_PLACE)
    names = numpy.arange(len(mesh.points))
    names[border] = border[first[same]]
    return QuadMesh(mesh.points, names[mesh.quads])
