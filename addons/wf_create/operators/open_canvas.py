# Opens the Create 3D workspace: the canvas on the left, a 3D viewport on the right.
import bpy

from .. import state
from ..canvas.tree import TREE_ID, ensure_canvas
from ..core.profiles import Profile

WORKSPACE_NAME = "Create 3D"
_CANVAS_FACTOR = 0.45
_FRAME_DELAY_SECONDS = 0.2


def _largest_viewport(screen: bpy.types.Screen) -> bpy.types.Area | None:
    viewports = [area for area in screen.areas if area.type == "VIEW_3D"]
    return max(viewports, key=lambda area: area.width * area.height, default=None)


def _window_region(area: bpy.types.Area) -> bpy.types.Region | None:
    return next((region for region in area.regions if region.type == "WINDOW"), None)


def _create_workspace(context: bpy.types.Context, tree: bpy.types.NodeTree) -> bpy.types.WorkSpace:
    window = context.window
    if _largest_viewport(window.screen) is None:
        raise RuntimeError("the current workspace has no 3D viewport to split")
    before = set(context.blend_data.workspaces)
    with context.temp_override(window=window, workspace=window.workspace):
        bpy.ops.workspace.duplicate()
    workspace = next(item for item in context.blend_data.workspaces if item not in before)
    try:
        _show_canvas(context, window, workspace.screens[0], tree)
    except RuntimeError:
        # The copy is ours and half built; its screen goes with it.
        context.blend_data.batch_remove(ids=[workspace, *workspace.screens])
        raise
    workspace.name = WORKSPACE_NAME
    return workspace


def _show_canvas(
    context: bpy.types.Context,
    window: bpy.types.Window,
    screen: bpy.types.Screen,
    tree: bpy.types.NodeTree,
) -> None:
    viewport = _largest_viewport(screen)
    if viewport is None:
        raise RuntimeError("the copied workspace has no 3D viewport to split")
    areas = set(screen.areas)
    with context.temp_override(window=window, screen=screen, area=viewport):
        bpy.ops.screen.area_split(direction="VERTICAL", factor=_CANVAS_FACTOR)
    split = [area for area in screen.areas if area not in areas]
    canvas = min([viewport, *split], key=lambda area: area.x)
    # Area.type only takes effect on a screen shown in a window; the operator works on any screen.
    with context.temp_override(window=window, screen=screen, area=canvas):
        bpy.ops.screen.space_type_set_or_cycle(space_type="NODE_EDITOR")
    space = canvas.spaces.active
    space.tree_type = TREE_ID
    space.node_tree = tree
    space.show_region_ui = False


def frame_canvas() -> None:
    # The new area has no size until the workspace is drawn, so framing waits for a later tick.
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            region = _window_region(area)
            if area.ui_type != TREE_ID or region is None or area.width <= 1:
                continue
            with bpy.context.temp_override(window=window, area=area, region=region):
                bpy.ops.node.view_all()


def unregister_timer() -> None:
    if bpy.app.timers.is_registered(frame_canvas):
        bpy.app.timers.unregister(frame_canvas)


class WF_CREATE_OT_open_canvas(bpy.types.Operator):
    bl_idname = "wf_create.open_canvas"
    bl_label = "Create 3D"
    bl_description = "Open the Create 3D canvas to turn an image into a 3D model"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        tree = ensure_canvas(context.blend_data)
        state.warm_up_engine(Profile(context.window_manager.wf_create.profile))
        if context.window is None:
            self.report({"INFO"}, f"Canvas ready: {tree.name}")
            return {"FINISHED"}

        workspace = context.blend_data.workspaces.get(WORKSPACE_NAME)
        try:
            if workspace is None:
                workspace = _create_workspace(context, tree)
        except (RuntimeError, StopIteration) as error:
            self.report({"WARNING"}, f"Canvas ready, but the workspace could not open: {error}")
            return {"FINISHED"}

        context.window.workspace = workspace
        unregister_timer()
        bpy.app.timers.register(frame_canvas, first_interval=_FRAME_DELAY_SECONDS)
        self.report({"INFO"}, f"Opened the {WORKSPACE_NAME} workspace")
        return {"FINISHED"}
