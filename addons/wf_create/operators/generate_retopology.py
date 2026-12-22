# Generate Retopology: read the one selected mesh, let the worker turn it into quads, and when the
# job ends put them over the original, which is only hidden.
import functools
from dataclasses import dataclass

import bpy
from mathutils import Matrix

from .. import completion, state
from ..properties import retopology_source
from ..runtime.jobs import JobState, Outcome
from ..runtime.retopology import Quads
from ..services.retopology import (
    measure_sides,
    mirror_planes,
    needs_measuring,
    place_quads,
    read_surface,
)


@dataclass(frozen=True)
class _Pending:
    # Names change and an undo frees datablocks; the session id stays with the object.
    source: int
    to_local: Matrix
    run: state.Run[Quads]


def selected_source(context: bpy.types.Context) -> bpy.types.Object:
    meshes = [obj for obj in context.selected_objects if obj.type == "MESH"]
    if not meshes:
        raise ValueError("Select a mesh first.")
    if len(meshes) > 1:
        raise ValueError(f"{len(meshes)} meshes are selected. Select only one.")
    return retopology_source(meshes[0])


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
    result = place_quads(source, quads.points, quads.faces, pending.to_local, source.users_scene[0])
    _show(context.view_layer, source, result)
    if bpy.ops.ed.undo_push.poll():
        bpy.ops.ed.undo_push(message="Generate Retopology")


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
            surface = read_surface(source, context.evaluated_depsgraph_get())
            if needs_measuring(source):
                measure_sides(source, surface)
            quads, planes = source.wf_create_retopology.quads, mirror_planes(source, surface)
            run = state.start_retopology(surface.points, surface.triangles, quads, planes)
        except (RuntimeError, ValueError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        pending = _Pending(source.session_uid, surface.to_local, run)
        completion.watch(functools.partial(_finish, pending))
        self.report({"INFO"}, f"Generating the retopology of {source.name}")
        return {"FINISHED"}
