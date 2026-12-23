# What the 3D view shows of the retopology, asked by the shortcuts, the panel and the drawings.
import bpy

from . import state
from .core.heat import Brush
from .selection import selected_source

TAB = "WorkFlow"


def panel_is_open(area: bpy.types.Area) -> bool:
    return area.spaces.active.show_region_ui and any(
        region.active_panel_category == TAB for region in area.regions if region.type == "UI"
    )


def heat_is_wanted(context: bpy.types.Context) -> bool:
    settings = context.window_manager.wf_create
    return (
        settings.show_heat
        and settings.retopology_tab == "HEAT"
        and context.space_data.overlay.show_overlays
        and panel_is_open(context.area)
    )


def brush_in_hand(context: bpy.types.Context) -> Brush:
    # Put aside, not down, while the map is hidden, the mesh is edited or its quads are being made.
    view = context.space_data
    if view is None or view.type != "VIEW_3D" or context.mode != "OBJECT":
        return Brush.NONE
    if not heat_is_wanted(context) or state.retopology_running():
        return Brush.NONE
    try:
        selected_source(context)
    except ValueError:
        return Brush.NONE
    return Brush[context.window_manager.wf_create.heat_brush]
