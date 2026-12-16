import bpy

IMAGE_COLOR = (0.95, 0.6, 0.2, 1.0)
MESH_COLOR = (0.35, 0.7, 0.95, 1.0)
PARTS_COLOR = (0.4, 0.8, 0.4, 1.0)


class WF_CreateSocketImage(bpy.types.NodeSocket):
    bl_idname = "WF_CreateSocketImage"
    bl_label = "Image"

    def draw(
        self,
        context: bpy.types.Context,
        layout: bpy.types.UILayout,
        node: bpy.types.Node,
        text: str,
    ) -> None:
        layout.label(text=text)

    def draw_color(self, context: bpy.types.Context, node: bpy.types.Node) -> tuple[float, ...]:
        return IMAGE_COLOR


class WF_CreateSocketMesh(bpy.types.NodeSocket):
    bl_idname = "WF_CreateSocketMesh"
    bl_label = "Mesh"

    def draw(
        self,
        context: bpy.types.Context,
        layout: bpy.types.UILayout,
        node: bpy.types.Node,
        text: str,
    ) -> None:
        layout.label(text=text)

    def draw_color(self, context: bpy.types.Context, node: bpy.types.Node) -> tuple[float, ...]:
        return MESH_COLOR


class WF_CreateSocketParts(bpy.types.NodeSocket):
    bl_idname = "WF_CreateSocketParts"
    bl_label = "Parts"

    def draw(
        self,
        context: bpy.types.Context,
        layout: bpy.types.UILayout,
        node: bpy.types.Node,
        text: str,
    ) -> None:
        layout.label(text=text)

    def draw_color(self, context: bpy.types.Context, node: bpy.types.Node) -> tuple[float, ...]:
        return PARTS_COLOR


classes = (WF_CreateSocketImage, WF_CreateSocketMesh, WF_CreateSocketParts)
