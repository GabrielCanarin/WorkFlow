# Opens the Create 3D workspace: the canvas on the left, a 3D viewport on the right.
import bpy

from ..canvas.tree import TREE_ID, ensure_canvas

WORKSPACE_NAME = "Create 3D"
_CANVAS_FACTOR = 0.45


def _largest_viewport(screen: bpy.types.Screen) -> bpy.types.Area | None:
    viewports = [area for area in screen.areas if area.type == "VIEW_3D"]
    return max(viewports, key=lambda area: area.width * area.height, default=None)


def _window_region(area: bpy.types.Area) -> bpy.types.Region | None:
    return next((region for region in area.regions if region.type == "WINDOW"), None)


def _create_workspace(context: bpy.types.Context, tree: bpy.types.NodeTree) -> bpy.types.WorkSpace:
    window = context.window
    before = set(context.blend_data.workspaces)
    with context.temp_override(window=window, workspace=window.workspace):
        bpy.ops.workspace.duplicate()
    workspace = next(item for item in context.blend_data.workspaces if item not in before)
    workspace.name = WORKSPACE_NAME

    screen = workspace.screens[0]
    viewport = _largest_viewport(screen)
    if viewport is None:
        raise RuntimeError("the current workspace has no 3D viewport to split")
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

    region = _window_region(canvas)
    if region is not None:
        with context.temp_override(window=window, screen=screen, area=canvas, region=region):
            bpy.ops.node.view_all()
    return workspace


class WF_CREATE_OT_open_canvas(bpy.types.Operator):
    bl_idname = "wf_create.open_canvas"
    bl_label = "Create 3D"
    bl_description = "Open the Create 3D canvas to turn an image into a 3D model"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        tree = ensure_canvas(context.blend_data)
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
        self.report({"INFO"}, f"Opened the {WORKSPACE_NAME} workspace")
        return {"FINISHED"}
