# A mesh that the user cut into parts: every part gets quads of its own, side by side with the
# others, and then they are made to fit.
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import bpy
import numpy

from ...core.mirror import Plane
from ...core.quads import dense_quads
from ...runtime.heat import Heat, Strokes
from ...runtime.path_run import PathQuads, PathTask, Stage
from ...runtime.retopology import Cuts, Drawing
from ...services.polylines import Line, reflected, resampled
from ...services.sections import Cut, Divided, Section, along_mirror
from ...services.step_files import lines_of, paint_on
from ...services.surface_drawn import stretches
from ...services.surface_heat import facing_of, heat_map, on_places, quad_sizes
from ...services.surface_needs import needed_by
from ...services.surface_topology import Surface, connected_labels, in_one_place
from ..alike import exactly_alike
from ..groups import all_run, groups_at_once
from ..measure import quad_side
from ..notes import Notes
from ..quad_mesh import QuadMesh, edge_uses, median_edge, put_together
from ..seat import Seat
from ..seated import seated
from .bands import Band, band_between
from .borders import Part
from .fitted import fitted
from .halves import below_mirror, parted
from .patches import Patch, patch_in

# In quads: how closely a drawn line is looked at, and how far paint reaches beside a section.
_STEP, _BESIDE = 0.25, 2.0
# As a share of the size of a mesh: points this close are one.
_SAME_PLACE = 1e-6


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
    mesh, cuts = (task.points, task.triangles), _seated_cuts(cuts, seat)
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
    mesh, part = _put_together(made, divided, mirror, halved=any(halved))
    return QuadMesh(seat.back(mesh.points), mesh.quads), part


def _seated_cuts(cuts: Cuts, seat: Seat) -> list[Cut]:
    lines = lines_of(cuts.lines.named(), "line")
    return [
        Cut(Line(seat.placed(line.points), line.closed), bool(alone), bool(around))
        for line, alone, around in zip(lines, cuts.alone, cuts.around, strict=True)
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
    parts: dict[int, Part | Band | Patch] = {}
    for number in numbers:
        small = _as_small(number, divided, plan)
        if small is not None:
            parts[number] = small
    left = [number for number in numbers if number not in parts]
    # The longest one first, so that none is left alone at the end.
    left.sort(key=lambda number: -plan.counts[number])
    drawn = _by_section(task.drawing, divided, plan)
    tasks = [_task_of(number, task, divided, plan, drawn) for number in left]
    for number, quads in zip(left, _run(tasks, folder, notes), strict=True):
        mesh = QuadMesh(numpy.asarray(quads.points, dtype=numpy.float64), quads.faces)
        parts[number] = Part(mesh, median_edge(mesh), divided.sections[number].mirror)
    notes.begin(Stage.CHECK)
    order = {number: at for at, number in enumerate(numbers)}
    seams = [
        replace(seam, parts=tuple(order[part] for part in seam.parts)) for seam in divided.seams
    ]
    walls = [divided.sections[number].walls for number in numbers]
    meshes = fitted([parts[number] for number in numbers], walls, seams)
    return {
        number: _as_alike(mesh, divided.sections[number].mirror)
        for number, mesh in zip(numbers, meshes, strict=True)
    }


def _run(tasks: Sequence[PathTask], folder: Path, notes: Notes) -> list[PathQuads]:
    return all_run(tasks, folder, notes, groups_at_once()) if tasks else []


def _as_small(number: int, divided: Divided, plan: _Plan) -> Band | Patch | None:
    # What is too small for rows of its own is laid between the parts around it.
    section = divided.sections[number]
    lines = [seam.line for seam in divided.seams if number in seam.parts]
    quad = quad_side(section.points, section.triangles, plan.counts[number])
    given = section.points, section.triangles, lines, quad, section.mirror
    return band_between(*given) or patch_in(*given)


def _task_of(
    number: int,
    task: PathTask,
    divided: Divided,
    plan: _Plan,
    drawn: Sequence[tuple[int, Line]],
) -> PathTask:
    section = divided.sections[number]
    lines = [(line.points, line.closed) for own, line in drawn if own == number]
    return replace(
        task,
        points=section.points,
        triangles=section.triangles,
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
    used, quads = numpy.unique(mesh.quads, return_inverse=True)
    mesh = QuadMesh(mesh.points[used], quads.reshape(-1, 4))
    return mesh if mirror is None else exactly_alike(mesh, mirror)


def _put_together(
    made: dict[int, QuadMesh], divided: Divided, mirror: Plane | None, *, halved: bool
) -> tuple[QuadMesh, numpy.ndarray]:
    meshes = [
        made[number] if section.image_of is None else _image(made[section.image_of], mirror)
        for number, section in enumerate(divided.sections)
    ]
    first, second = numpy.array(divided.together, dtype=numpy.int64).reshape(-1, 2).T
    own = connected_labels(len(meshes), first, second)
    over = [halved and section.mirror is not None for section in divided.sections]
    meshes = [
        parted(mesh, mirror) if both else mesh for mesh, both in zip(meshes, over, strict=True)
    ]
    part = numpy.repeat(own, [len(mesh.quads) for mesh in meshes])
    mesh = put_together(meshes)
    for one, _ in divided.together:
        mesh = _welded(mesh, part, own[one])
    if halved:
        over = numpy.repeat(over, [len(each.quads) for each in meshes])
        part = numpy.where(over & below_mirror(mesh, mirror), part + len(meshes), part)
    used, quads = numpy.unique(mesh.quads, return_inverse=True)
    mesh = QuadMesh(mesh.points[used], quads.reshape(-1, 4))
    # The largest part first.
    numbers, part, sizes = numpy.unique(part, return_inverse=True, return_counts=True)
    rank = numpy.empty(len(numbers), dtype=numpy.int64)
    rank[numpy.argsort(-sizes, kind="stable")] = numpy.arange(len(numbers))
    return mesh, rank[part.reshape(-1)]


def _image(mesh: QuadMesh, mirror: Plane) -> QuadMesh:
    return QuadMesh(reflected(mesh.points, mirror), mesh.quads[:, ::-1])


def _welded(mesh: QuadMesh, part: numpy.ndarray, number: int) -> QuadMesh:
    # Both sides of a cut inside one part have their vertices in the same places.
    edges, uses = edge_uses(mesh.quads[part == number])
    border = numpy.unique(edges[uses == 1])
    first, same = in_one_place(mesh.points[border], _SAME_PLACE)
    names = numpy.arange(len(mesh.points))
    names[border] = border[first[same]]
    return QuadMesh(mesh.points, names[mesh.quads])
