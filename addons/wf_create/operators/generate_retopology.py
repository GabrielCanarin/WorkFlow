# Generate Retopology: read the one selected mesh, let the worker turn it into quads, and when the
# job ends put them over the original, which is only hidden.
import functools
from dataclasses import dataclass

import bpy
from mathutils import Matrix

from .. import completion, heat_reader, state
from ..runtime.heat import Strokes
from ..runtime.jobs import JobState, Outcome
from ..runtime.retopology import Lines, Quads
from ..selection import selected_source
from ..services.hard_edges import mark_hard_edges
from ..services.retopology import (
    measure_sides,
    needs_measuring,
    place_quads,
    read_surface,
    tuning_of,
)
from ..services.saved_lines import Kind, lines_in_engine


@dataclass(frozen=True)
class _Pending:
    # Names change and an undo frees datablocks; the session id stays with the object.
    source: int
    to_local: Matrix
    run: state.Run[Quads]
    # What tells the mesh and its settings from another, to start the next run from this one.
    mesh: heat_reader.Key
    purpose: heat_reader.Purpose
    # The settings may change while it runs.
    hard_angle: float | None


def _finish(pending: _Pending, finished: JobState) -> None:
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
    heat_reader.keep_shape(pending.mesh, pending.purpose, quads.shape)
    result = place_quads(
        source,
        quads.points,
        quads.faces,
        pending.to_local,
        source.users_scene[0],
        paint=quads.paint,
    )
    if pending.hard_angle is not None:
        mark_hard_edges(result.data, pending.hard_angle)
    _show(context.view_layer, source, result)
    if bpy.ops.ed.undo_push.poll():
        bpy.ops.ed.undo_push(message="Generate Retopology")


def _saved(source: bpy.types.Object, to_local: Matrix, kind: Kind) -> Lines:
    lines = lines_in_engine(source, to_local, kind)
    return Lines.of([(line.points, line.closed) for line in lines])


def _show(layer: bpy.types.ViewLayer, source: bpy.types.Object, result: bpy.types.Object) -> None:
    # The scene of the mesh may not be the one on screen.
    layer.update()
    if result.name not in layer.objects:
        return
    for obj in layer.objects:
        obj.select_set(obj == result)
    layer.objects.active = result
    source.hide_set(True)


class WF_CREATE_OT_generate_retopology(bpy.types.Operator):
    bl_idname = "wf_create.generate_retopology"
    bl_label = "Generate Retopology"
    bl_description = (
        "Make a clean mesh of quads over the selected one, which is only hidden. "
        "Generating again replaces the last result"
    )

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        if context.mode != "OBJECT":
            cls.poll_message_set("Go back to Object Mode first")
            return False
        return state.job is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        try:
            source = selected_source(context)
            if state.job_running():
                raise RuntimeError("Another task is already running.")
            depsgraph = context.evaluated_depsgraph_get()
            surface = read_surface(source, depsgraph)
            if needs_measuring(source):
                measure_sides(source, surface)
            settings = source.wf_create_retopology
            mesh = heat_reader.mesh_key(source, source.evaluated_get(depsgraph).data)
            purpose = heat_reader.purpose_of(source, surface.to_local)
            quads, planes, _ = purpose
            run = state.start_retopology(
                surface.points,
                surface.triangles,
                quads,
                planes,
                tuning=tuning_of(source),
                detail=settings.detail / 100,
                relief=settings.relief / 100,
                heat=heat_reader.known_heat(source, depsgraph),
                shape=heat_reader.known_shape(mesh, purpose),
                drawn=_saved(source, surface.to_local, Kind.DRAWN),
                erased=_saved(source, surface.to_local, Kind.ERASED),
                strokes=None if surface.paint is None else Strokes(surface.facing, surface.paint),
            )
        except (RuntimeError, ValueError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        hard_angle = settings.hard_angle if settings.hard_edges else None
        pending = _Pending(source.session_uid, surface.to_local, run, mesh, purpose, hard_angle)
        completion.watch(functools.partial(_finish, pending))
        self.report({"INFO"}, f"Generating the retopology of {source.name}")
        return {"FINISHED"}
