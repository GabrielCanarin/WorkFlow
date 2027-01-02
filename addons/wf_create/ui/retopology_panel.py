import bpy

from .. import sides_check, state
from ..core.heat import Brush
from ..core.mirror import AXES
from ..core.pen import FlowTool
from ..core.text import wrap_lines
from ..on_screen import TAB, TOOL_MIRRORS
from ..operators.cancel_retopology import WF_CREATE_OT_cancel_retopology
from ..operators.erase_flow_lines import WF_CREATE_OT_erase_flow_lines
from ..operators.erase_heat_paint import WF_CREATE_OT_erase_heat_paint
from ..operators.flip_mirror import WF_CREATE_OT_flip_mirror
from ..operators.generate_retopology import WF_CREATE_OT_generate_retopology
from ..operators.pick_flow_tool import WF_CREATE_OT_pick_flow_tool
from ..operators.pick_heat_brush import WF_CREATE_OT_pick_heat_brush
from ..runtime.jobs import JobState
from ..selection import selected_source
from ..services.retopology import own_results

# What Blender gives to the name of a property, so that the rows line up.
_LABEL_SHARE = 0.4
# What the eye beside the tabs shows and hides. Settings has nothing to show on the model.
SHOWN = {"HEAT": "show_heat", "FLOW": "show_lines"}
# What each tool of the flow makes.
_MAKES = {FlowTool.DRAW: "Lines", FlowTool.CUT: "Parts"}


class WF_CREATE_PT_retopology(bpy.types.Panel):
    bl_label = "Retopology"
    bl_idname = "WF_CREATE_PT_retopology"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = TAB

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
        sides_check.pending(source)
        self._draw_mirror(settings, context.window_manager.wf_create)
        self._draw_tabs(settings, context.window_manager.wf_create)
        self._draw_quads(settings)
        self._draw_error(context, job)
        row = layout.row()
        row.scale_y = 1.6
        row.operator(WF_CREATE_OT_generate_retopology.bl_idname, icon="MOD_REMESH")

    def _draw_quads(self, settings: bpy.types.PropertyGroup) -> None:
        row = labelled_row(self.layout.column(), "Quads")
        row.use_property_split = False
        if not settings.auto_quads:
            row.prop(settings, "quads", text="")
        row.prop(settings, "auto_quads", toggle=True)

    def _draw_mirror(
        self, settings: bpy.types.PropertyGroup, view: bpy.types.PropertyGroup
    ) -> None:
        column = self.layout.column(align=True)
        row = column.row(align=True, heading="Mirror")
        for axis, name in enumerate(AXES):
            row.prop(settings, "mirror", index=axis, text=name, toggle=True)
        if not any(settings.mirror):
            return
        eye = "HIDE_OFF" if view.show_mirror else "HIDE_ON"
        row.separator()
        row.prop(view, "show_mirror", text="", icon=eye, emboss=False)
        row = labelled_row(column, "Keep")
        for axis, name in enumerate(AXES):
            if settings.mirror[axis]:
                sign = "-" if settings.mirror_below[axis] else "+"
                row.operator(WF_CREATE_OT_flip_mirror.bl_idname, text=sign + name).axis = axis
            else:
                row.label(text="")
        row.separator()
        row.label(text="", icon="BLANK1")

    def _draw_tabs(self, settings: bpy.types.PropertyGroup, view: bpy.types.PropertyGroup) -> None:
        layout = self.layout
        layout.separator(type="LINE")
        row = layout.row()
        row.use_property_split = False
        tabs = row.row()
        tabs.scale_y = 1.2
        tabs.prop(view, "retopology_tab", expand=True)
        shown = SHOWN.get(view.retopology_tab)
        if shown is None:
            row.label(text="", icon="BLANK1")
        else:
            eye = "HIDE_OFF" if getattr(view, shown) else "HIDE_ON"
            row.prop(view, shown, text="", icon=eye, emboss=False)
        if view.retopology_tab == "HEAT":
            column = layout.column(align=True)
            column.prop(settings, "detail", slider=True)
            column.prop(settings, "relief", slider=True)
            self._draw_brushes(settings, view)
        elif view.retopology_tab == "FLOW":
            self._draw_flow(settings, view)
        else:
            self._draw_settings(settings)
        layout.separator(type="LINE")

    def _draw_settings(self, settings: bpy.types.PropertyGroup) -> None:
        self.layout.prop(settings, "smooth", slider=True)
        column = self.layout.column(align=True)
        column.prop(settings, "hard_edges")
        if settings.hard_edges:
            column.prop(settings, "hard_angle")

    def _draw_flow(self, settings: bpy.types.PropertyGroup, view: bpy.types.PropertyGroup) -> None:
        column = self.layout.column()
        column.enabled = view.show_lines
        for tool, makes in _MAKES.items():
            cuts = tool is FlowTool.CUT
            row = labelled_row(column, makes)
            row.operator(
                WF_CREATE_OT_pick_flow_tool.bl_idname,
                text=tool.value,
                depress=view.flow_tool == tool.name,
            ).tool = tool.name
            two_sides = lines_have_two_sides(settings, cuts=cuts)
            repeat_button(row, view, TOOL_MIRRORS[tool], enabled=two_sides)
            erase = row.row(align=True)
            erase.enabled = any(line.cut is cuts for line in settings.lines)
            erase.operator(
                WF_CREATE_OT_erase_flow_lines.bl_idname, text="", icon="TRASH"
            ).cuts = cuts

    def _draw_brushes(
        self, settings: bpy.types.PropertyGroup, view: bpy.types.PropertyGroup
    ) -> None:
        column = self.layout.column(align=True)
        column.enabled = view.show_heat
        row = labelled_row(column, "Brush")
        for brush in (Brush.PAINT, Brush.BLEND):
            row.operator(
                WF_CREATE_OT_pick_heat_brush.bl_idname,
                text=brush.value,
                depress=view.heat_brush == brush.name,
            ).brush = brush.name
        repeat_button(row, view, "brush_mirror", enabled=any(settings.mirror))
        row.operator(WF_CREATE_OT_erase_heat_paint.bl_idname, text="", icon="TRASH")
        if view.heat_brush != Brush.NONE.name:
            column.prop(view, "brush_size", slider=True)
            column.prop(view, "brush_strength", slider=True)

    def _draw_error(self, context: bpy.types.Context, job: JobState | None) -> None:
        if job is None or job.error is None:
            return
        width = context.region.width / context.preferences.system.ui_scale
        column = self.layout.column(align=True)
        for index, line in enumerate(wrap_lines(job.error, width)):
            column.label(text=line, icon="BLANK1" if index else "ERROR")


def labelled_row(column: bpy.types.UILayout, text: str) -> bpy.types.UILayout:
    # Buttons in line with the properties. Blender only does it by itself for a property.
    split = column.split(factor=_LABEL_SHARE, align=True)
    label = split.row()
    label.alignment = "RIGHT"
    label.label(text=text)
    return split.row(align=True)


def lines_have_two_sides(settings: bpy.types.PropertyGroup, *, cuts: bool) -> bool:
    # Also those left from a mirror that is off by now: Shift erases both sides of one, or one.
    return any(settings.mirror) or any(
        any(line.mirror) for line in settings.lines if line.cut is cuts
    )


def repeat_button(
    row: bpy.types.UILayout, view: bpy.types.PropertyGroup, name: str, *, enabled: bool
) -> None:
    button = row.row(align=True)
    button.enabled = enabled
    button.prop(view, name, text="", icon="MOD_MIRROR", toggle=True)


def faces_text(source: bpy.types.Object) -> str:
    faces = f"{len(source.data.polygons):,}"
    made = own_results(source)
    if not made:
        return f"{faces} faces"
    return f"{faces} → {sum(len(each.data.polygons) for each in made):,} quads"
