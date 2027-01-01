# The whole path of one mesh, from its triangles to its finished quads.
from collections.abc import Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path

import bpy
import numpy

from ..core.mirror import Plane
from ..core.quads import dense_quads
from ..runtime.path_run import PathQuads, PathTask, Stage, tell_stage
from ..runtime.programs import ProgramError
from ..runtime.retopology import Retopology, retopologize
from ..services.step_files import paint_on
from ..services.surface_needs import needed_by
from ..services.surface_smooth import smoothed_quads
from ..services.surface_topology import quad_vertex_normals
from .alike import exactly_alike, with_other_sides
from .by_hand import ByHand
from .crumbs import crumbs_of
from .faults import faults
from .groups import quads_of_groups
from .maker import Made, Maker, no_tubes
from .notes import Notes
from .panes import Panes, may_be_panes
from .pieces import Pieces
from .quad_mesh import QuadMesh, put_together
from .seat import Seat
from .sound import sound
from .verdict import Verdict

# Whether a shape is one of loose pieces is asked for so many quads when nobody said how many.
_ABOUT = 5_000
# A shape of thin plates gets so many quads at least. Those are the largest, so nothing that is too
# thick for them is a plate.
_FEWEST = 100
# In quads: how much surface a loose piece has that is worth a quad.
_SPECK = 0.01
# How wrong a mesh is when it is looked at more closely, and when the engine alone is asked too. Of
# loose pieces only what is torn counts: narrow and slanted ones have quads that look bad anyway.
_DOUBTFUL, _BAD, _TORN = 8.0, 35.0, 6.0


def run(folder: Path) -> None:
    # As `runtime/path_run.py` asks for it.
    notes = Notes(partial(tell_stage, folder))
    task = PathTask.load(folder)
    made = finished_quads(task, folder, notes)
    notes.add(f"{len(made.quads)} quads")
    paint = None
    with notes.without("the paint on the quads"):
        paint = _painted(task, made)
    PathQuads(made.points, made.quads, notes.text, paint).save(folder)


def finished_quads(task: PathTask, folder: Path, notes: Notes) -> QuadMesh:
    notes.begin(Stage.CLEAN)
    points, triangles = sound(task.points.astype(numpy.float64), task.triangles)
    # A part of a larger mesh has its seat already, and both sides.
    seat = Seat() if task.middle is not None else Seat.of(points, task.planes)
    points, planes = seat.placed(points), tuple(map(seat.plane, task.planes))
    if planes:
        points, triangles = with_other_sides(points, triangles, planes)
    if task.middle is None:
        by_hand = ByHand.of(task).seated(seat, planes)
        task = replace(task, strokes=by_hand.strokes, drawing=by_hand.drawing)
    task = replace(task, points=points, triangles=triangles, planes=planes)
    made = _made(task, folder, notes)
    # There are quads by now: nothing after them may cost them.
    with notes.without("taking loose flakes out"):
        made = _without_flakes(made, notes)
    if planes and not made.apart:
        with notes.without("sides alike to the last digit"):
            made = _with_exact_sides(made, planes, notes)
    if task.middle is None:
        notes.begin(Stage.CHECK)
        with notes.without("a check"):
            made = replace(made, mesh=_checked(made, task, folder, notes))
    if not len(made.mesh.quads) or not numpy.isfinite(made.mesh.points).all():
        raise ProgramError("The path made no quads that can be used.")
    with notes.without("smoothing"):
        points = smoothed_quads(made.mesh.points, made.mesh.quads, task.smooth)
        made = replace(made, mesh=QuadMesh(points, made.mesh.quads))
    return QuadMesh(seat.back(made.mesh.points), made.mesh.quads)


def _painted(task: PathTask, made: QuadMesh) -> numpy.ndarray | None:
    # What was painted stays on the quads, to be seen and changed there too.
    if task.strokes is None:
        return None
    facing = quad_vertex_normals(made.points, made.quads)
    return paint_on({"points": task.points} | task.strokes.named(), made.points, facing)


def _made(task: PathTask, folder: Path, notes: Notes) -> Made:
    if task.middle is None:
        pieces = Pieces(task.points, task.triangles, task.count or _ABOUT, None)
        if pieces.apart or may_be_panes(pieces, _FEWEST):
            count = task.count or needed_by(*pieces.mesh, dense_quads(None), bpy.data.scenes[0])
            own = Pieces(*pieces.mesh, count, None)
            # A thin plate has no room for the voxels that make a closed mesh one skin.
            if pieces.apart or len(Panes(own, alike=bool(task.planes))) == len(own.areas):
                return _made_of_pieces(own, task, folder, notes)
    with Maker(task, folder, notes) as maker:
        return maker.made()


def _made_of_pieces(pieces: Pieces, task: PathTask, folder: Path, notes: Notes) -> Made:
    borders, count = pieces.rims.reshape(-1, 3), pieces.count
    numbers, crumbs = crumbs_of(pieces, alike=bool(task.planes))
    laid = [crumbs]
    if len(numbers):
        notes.add(f"{len(numbers)} tiny pieces of {len(crumbs.quads)} quads")
    nothing = numpy.flatnonzero(pieces.areas < _SPECK * pieces.quad**2)
    done = numpy.union1d(numbers, nothing)
    if len(done) < len(pieces.areas):
        # What was asked for holds all of them. A count of our own is for the ones worth looking at.
        rest = max(count - len(crumbs.quads), count // 2) if task.count else count
        others = Pieces(*pieces.without(done), rest, pieces.middle)
        laid.append(_on_single_walls(others, task, rest, folder, notes))
    mesh = put_together(laid)
    return Made(mesh, no_tubes(mesh), count, borders, apart=True, hard=True)


def _on_single_walls(
    pieces: Pieces, task: PathTask, count: int, folder: Path, notes: Notes
) -> QuadMesh:
    panes = Panes(pieces, alike=bool(task.planes))
    if panes:
        notes.add(f"quads are laid on one wall of {len(panes)} panes")
        count = panes.count(count)
        pieces = Pieces(*panes.one_wall, count, pieces.middle)
    points, triangles = pieces.mesh
    own = replace(task, points=points, triangles=triangles, smooth=0.0)
    return panes.closed(quads_of_groups(pieces, own, count, folder, notes))


def _without_flakes(made: Made, notes: Notes) -> Made:
    # Two quads on the same four corners that nothing else holds have no volume: a scrap that is
    # left where a hole was closed.
    quads = made.mesh.quads
    uses = numpy.bincount(quads.ravel(), minlength=len(made.mesh.points))
    same, alike = numpy.unique(
        numpy.sort(quads, axis=1), axis=0, return_inverse=True, return_counts=True
    )[1:]
    flakes = (alike[same.ravel()] == 2) & (uses[quads] == 2).all(axis=1)
    if not flakes.any():
        return made
    notes.add(f"{flakes.sum()} loose flakes taken out")
    used, left = numpy.unique(quads[~flakes], return_inverse=True)
    mesh = QuadMesh(made.mesh.points[used], left.reshape(-1, 4))
    return replace(made, mesh=mesh, tubes=made.tubes[~flakes])


def _with_exact_sides(made: Made, planes: Sequence[Plane], notes: Notes) -> Made:
    mesh = exactly_alike(made.mesh, min(planes, key=lambda plane: plane.axis))
    before, after = (faults(each, made.borders, made.tubes) for each in (made.mesh, mesh))
    if after.no_worse_than(before):
        return replace(made, mesh=mesh)
    notes.add("without sides alike to the last digit")
    return made


def _checked(made: Made, task: PathTask, folder: Path, notes: Notes) -> QuadMesh:
    # A result that went badly is compared with what the engine alone makes of the shape, and the
    # less wrong one is handed over.
    verdict = Verdict(task.points, task.triangles, made.count, made.borders)
    if not _went_badly(made, verdict):
        return made.mesh
    notes.add("it went badly: the engine alone is asked too")
    by_hand = ByHand.of(task).one_side(task.planes)
    plain = Retopology(
        task.points,
        task.triangles,
        made.count,
        task.blender,
        task.engine_files,
        folder / "plain",
        task.planes,
        detail=task.detail,
        relief=task.relief,
        strokes=by_hand.strokes,
        drawing=by_hand.drawing,
    )
    try:
        quads = retopologize(plain, lambda *_: None, lambda: False)
    except ProgramError as error:
        notes.add(f"the engine alone broke: {error}")
        return made.mesh
    other = QuadMesh(numpy.asarray(quads.points, dtype=numpy.float64), quads.faces)
    wrong = verdict.wrong(made.mesh), verdict.wrong(other)
    notes.add(f"wrong: {wrong[0]:.1f}, of the engine alone {wrong[1]:.1f}")
    return other if wrong[1] < wrong[0] else made.mesh


def _went_badly(made: Made, verdict: Verdict) -> bool:
    if made.apart:
        return verdict.torn(made.mesh) > _TORN
    wrong = verdict.wrong(made.mesh, strays=made.hard)
    if wrong > _DOUBTFUL and not made.hard:
        wrong = verdict.wrong(made.mesh)
    has_holes = faults(made.mesh, made.borders, made.tubes).open > 0
    return wrong > _BAD or (has_holes and not made.hard)
