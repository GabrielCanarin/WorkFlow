# The retopology that the panel and the Retopology card share: read the mesh, let the worker turn it
# into quads, and when the job ends put them over the original, which is only hidden.
from collections.abc import Sequence
from dataclasses import dataclass

import bpy
from mathutils import Matrix

from .. import heat_reader, state
from ..core.quads import dense_quads
from ..runtime.heat import Strokes
from ..runtime.jobs import JobState, Outcome
from ..runtime.retopology import Cuts, Drawing, Quads
from ..services.flow_cuts import cuts_in_engine, mesh_to_cut, mirrors_of_quads
from ..services.flow_lines import lines_in_engine
from ..services.hard_edges import mark_hard_edges
from ..services.retopology import (
    follow_choices,
    measure_sides,
    mirror_planes,
    needs_measuring,
    place_parts,
    place_quads,
    read_surface,
)


@dataclass(frozen=True)
class Pending:
    # Names change and an undo frees datablocks; the session id stays with the object.
    source: int
    to_local: Matrix
    run: state.Run[Quads]
    # What tells the mesh and its settings from another, to start the next run from this one.
    mesh: heat_reader.Key
    purpose: heat_reader.Purpose
    # The settings may change while it runs.
    hard_angle: float | None


def start_quads(
    source: bpy.types.Object,
    depsgraph: bpy.types.Depsgraph,
    *,
    choices: bpy.types.PropertyGroup | None = None,
    tag: str = state.RETOPOLOGY,
) -> Pending:
    # A card brings its own choices; the panel changes the ones on the mesh.
    surface = read_surface(source, depsgraph)
    if needs_measuring(source):
        measure_sides(source, surface)
    if choices is not None:
        follow_choices(source, choices)
    settings = source.wf_create_retopology
    mesh = heat_reader.mesh_key(source, source.evaluated_get(depsgraph).data)
    on = mirrors_of_quads(source)
    planes = mirror_planes(source, surface.to_local)
    planes, others = planes[: len(on)], planes[len(on) :]
    points, triangles = surface.points, surface.triangles
    if others:
        points, triangles = mesh_to_cut(points, triangles, others)
    strokes = None
    if surface.paint is not None:
        strokes = Strokes(surface.facing, surface.paint, surface.points if others else None)
    target = None if settings.auto_quads else settings.quads
    purpose = dense_quads(target), planes
    run = state.start_retopology(
        points,
        triangles,
        target,
        planes,
        detail=settings.detail / 100,
        relief=settings.relief / 100,
        smooth=settings.smooth / 100,
        heat=heat_reader.known_heat(source, depsgraph),
        prepared=heat_reader.known_surface(mesh, purpose),
        drawing=Drawing.of(
            [(line.points, line.closed) for line in lines_in_engine(source, surface.to_local, on)]
        ),
        cuts=Cuts.of(
            [
                (cut.line.points, cut.line.closed, (cut.alone, cut.around, cut.behind))
                for cut in cuts_in_engine(source, surface.to_local, on)
            ]
        ),
        strokes=strokes,
        tag=tag,
    )
    hard_angle = settings.hard_angle if settings.hard_edges else None
    return Pending(source.session_uid, surface.to_local, run, mesh, purpose, hard_angle)


def finish_quads(pending: Pending, finished: JobState) -> None:
    if finished.outcome is not Outcome.DONE:
        return
    context = bpy.context
    objects = context.blend_data.objects
    source = next((obj for obj in objects if obj.session_uid == pending.source), None)
    if source is None or not source.users_scene:
        return
    # The mesh about to be replaced may be the one being edited.
    if context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    quads = pending.run.result
    if quads.prepared is not None:
        heat_reader.keep_surface(pending.mesh, pending.purpose, quads.prepared)
    made = _placed(source, quads, pending.to_local)
    if pending.hard_angle is not None:
        for each in made:
            mark_hard_edges(each.data, pending.hard_angle)
    _show(context.view_layer, source, made)
    if bpy.ops.ed.undo_push.poll():
        bpy.ops.ed.undo_push(message="Generate Retopology")


def _placed(source: bpy.types.Object, quads: Quads, to_local: Matrix) -> list[bpy.types.Object]:
    made, scene = (quads.points, quads.faces), source.users_scene[0]
    if quads.parts is None:
        return [place_quads(source, *made, to_local, scene, paint=quads.paint)]
    return place_parts(source, *made, to_local, scene, part=quads.parts, paint=quads.paint)


def _show(
    layer: bpy.types.ViewLayer, source: bpy.types.Object, made: Sequence[bpy.types.Object]
) -> None:
    # The scene of the mesh may not be the one on screen.
    layer.update()
    if made[0].name not in layer.objects:
        return
    for obj in layer.objects:
        obj.select_set(obj in made)
    layer.objects.active = made[0]
    source.hide_set(True)
