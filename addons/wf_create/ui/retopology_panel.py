import bpy

from .. import sides_check, state
from ..core.mirror import AXES
from ..core.text import wrap_lines
from ..operators.cancel_retopology import WF_CREATE_OT_cancel_retopology
from ..operators.flip_mirror import WF_CREATE_OT_flip_mirror
from ..operators.generate_retopology import WF_CREATE_OT_generate_retopology, selected_source
from ..runtime.jobs import JobState
from ..services.retopology import needs_measuring

# What Blender gives to the name of a property, so that the rows line up.
_LABEL_SHARE = 0.4


class WF_CREATE_PT_retopology(bpy.types.Panel):
    bl_label = "Retopology"
    bl_idname = "WF_CREATE_PT_retopology"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "WorkFlow"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False

        job = state.retopology_job()
        if job is not None and job.running:
            layout.progress(factor=job.progress, text=job.message, type="BAR")
            layout.operator(WF_CREATE_OT_cancel_retopology.bl_idname, icon="CANCEL")
            return
        try:
            source = selected_source(context)
        except ValueError as reason:
            layout.label(text=str(reason), icon="INFO")
            return

        settings = source.wf_create_retopology
        row = layout.row()
        row.label(text=source.name, icon="MESH_DATA")
        size = row.row()
        size.alignment = "RIGHT"
        size.label(text=faces_text(source))
        if needs_measuring(source):
            sides_check.ask()
        self._draw_mirror(settings, context.window_manager.wf_create)
        layout.prop(settings, "quads")
        self._draw_error(context, job)
        row = layout.row()
        row.scale_y = 1.6
        row.operator(WF_CREATE_OT_generate_retopology.bl_idname, icon="MOD_REMESH")

    def _draw_mirror(
        self, settings: bpy.types.PropertyGroup, view: bpy.types.PropertyGroup
    ) -> None:
        column = self.layout.column(align=True)
        row = column.row(align=True, heading="Mirror")
        for axis, name in enumerate(AXES):
            row.prop(settings, "mirror", index=axis, text=name, toggle=True)
        if any(settings.mirror):
            eye = "HIDE_OFF" if view.show_mirror else "HIDE_ON"
            row.separator()
            row.prop(view, "show_mirror", text="", icon=eye, emboss=False)
        if not any(settings.mirror):
            return
        split = column.split(factor=_LABEL_SHARE)
        name = split.row()
        name.alignment = "RIGHT"
        name.label(text="Keep")
        row = split.row(align=True)
        for axis, name in enumerate(AXES):
            if settings.mirror[axis]:
                sign = "-" if settings.mirror_below[axis] else "+"
                row.operator(WF_CREATE_OT_flip_mirror.bl_idname, text=sign + name).axis = axis
            else:
                row.label(text="")
        row.separator()
        row.label(text="", icon="BLANK1")

    def _draw_error(self, context: bpy.types.Context, job: JobState | None) -> None:
        if job is None or job.error is None:
            return
        width = context.region.width / context.preferences.system.ui_scale
        column = self.layout.column(align=True)
        for index, line in enumerate(wrap_lines(job.error, width)):
            column.label(text=line, icon="BLANK1" if index else "ERROR")


def faces_text(source: bpy.types.Object) -> str:
    faces = f"{len(source.data.polygons):,}"
    result = source.wf_create_retopology.result
    if result is None or result.wf_create_retopology.source != source:
        return f"{faces} faces"
    return f"{faces} → {len(result.data.polygons):,} quads"
