# What the 3D view shows of the retopology, asked by the shortcuts, the panel and the drawings.
import bpy

from . import completion
from .core.heat import Brush
from .core.pen import FlowTool
from .selection import selected_source

TAB = "WorkFlow"
# In pixels: a click on the open tab folds the sidebar down to the names of the tabs, 26 wide, and
# Blender never leaves an open one under 90.
_FOLDED = 60.0
# The button of each tool of the flow that repeats its strokes across the mirror.
TOOL_MIRRORS = {FlowTool.DRAW: "pen_mirror", FlowTool.CUT: "knife_mirror"}


def panel_is_open(area: bpy.types.Area, scale: float) -> bool:
    return area.spaces.active.show_region_ui and any(
        region.width > _FOLDED * scale and region.active_panel_category == TAB
        for region in area.regions
        if region.type == "UI"
    )


def heat_is_wanted(context: bpy.types.Context) -> bool:
    return context.window_manager.wf_create.show_heat and _tab_is_open(context, "HEAT")


def lines_are_wanted(context: bpy.types.Context) -> bool:
    return context.window_manager.wf_create.show_lines and _tab_is_open(context, "FLOW")


def tint_is_wanted(context: bpy.types.Context) -> bool:
    # A colour over the model would be in the way of what is painted or drawn on it.
    return context.window_manager.wf_create.show_mirror and _tab_is_open(context, "SETTINGS")


def seam_is_wanted(context: bpy.types.Context) -> bool:
    # Beside the tools it says whether the next stroke is repeated.
    view = context.window_manager.wf_create
    buttons = {"HEAT": "brush_mirror", "FLOW": TOOL_MIRRORS.get(FlowTool[view.flow_tool])}
    repeats = buttons.get(view.retopology_tab)
    on = view.show_mirror and (repeats is None or getattr(view, repeats))
    return on and _tab_is_open(context, view.retopology_tab)


def brush_in_hand(context: bpy.types.Context) -> Brush:
    # Put aside, not down, while the map is hidden, the mesh is edited or its quads are being made.
    if not _can_draw(context) or not heat_is_wanted(context):
        return Brush.NONE
    return Brush[context.window_manager.wf_create.heat_brush]


def flow_tool_in_hand(context: bpy.types.Context) -> FlowTool:
    if not _can_draw(context) or not lines_are_wanted(context):
        return FlowTool.NONE
    return FlowTool[context.window_manager.wf_create.flow_tool]


def _tab_is_open(context: bpy.types.Context, tab: str) -> bool:
    return (
        context.window_manager.wf_create.retopology_tab == tab
        and context.space_data.overlay.show_overlays
        and panel_is_open(context.area, context.preferences.system.ui_scale)
    )


def _can_draw(context: bpy.types.Context) -> bool:
    view = context.space_data
    if view is None or view.type != "VIEW_3D" or context.mode != "OBJECT":
        return False
    if completion.quads_are_coming():
        return False
    try:
        selected_source(context)
    except ValueError:
        return False
    return True
