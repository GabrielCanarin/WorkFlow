import bpy

from .. import sides_check, state
from ..core.mirror import AXES, KEPT_SIDE
from ..core.text import wrap_lines
from ..operators.cancel_retopology import WF_CREATE_OT_cancel_retopology
from ..operators.generate_retopology import WF_CREATE_OT_generate_retopology, selected_source
from ..runtime.jobs import JobState
from ..services.retopology import needs_measuring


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
        column = layout.column(align=True)
        column.label(text=source.name, icon="MESH_DATA")
        column.label(text=faces_text(source), icon="BLANK1")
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
        for axis, side in enumerate(KEPT_SIDE):
            if settings.mirror[axis]:
                column.row(align=True).prop(settings, side, expand=True)

    def _draw_error(self, context: bpy.types.Context, job: JobState | None) -> None:
        if job is None or job.error is None:
            return
        width = context.region.width / context.preferences.system.ui_scale
        column = self.layout.column(align=True)
        for index, line in enumerate(wrap_lines(job.error, width)):
            column.label(text=line, icon="BLANK1" if index else "ERROR")


def faces_text(source: bpy.types.Object) -> str:
    faces = f"{len(source.data.polygons):,} faces"
    result = source.wf_create_retopology.result
    if result is None or result.wf_create_retopology.source != source:
        return faces
    return f"{faces}, now {len(result.data.polygons):,} quads"
