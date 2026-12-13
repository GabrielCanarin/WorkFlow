# The Image and 3D cards of the canvas. Drawing only reads values; the operators change them.
from pathlib import Path

import bpy
import bpy.utils.previews
from bpy.props import BoolProperty, FloatProperty, IntProperty, StringProperty

from .. import state
from .sockets import WF_CreateSocketImage, WF_CreateSocketMesh

TREE_ID = "WF_CreateTree"
GENERATE_ID = "wf_create.generate"
CANCEL_ID = "wf_create.cancel_generation"
LOAD_IMAGE_ID = "wf_create.load_image"
_THUMBNAIL_SCALE = 8.0

# Thumbnails of the card images, like a keymap list: created in register, freed in unregister.
_previews: bpy.utils.previews.ImagePreviewCollection | None = None


def open_previews() -> None:
    global _previews  # noqa: PLW0603 - the preview collection lives between register and unregister
    if _previews is None:
        _previews = bpy.utils.previews.new()


def close_previews() -> None:
    global _previews  # noqa: PLW0603 - the preview collection lives between register and unregister
    if _previews is not None:
        bpy.utils.previews.remove(_previews)
    _previews = None


def thumbnail(path: str) -> int:
    if _previews is None or not path:
        return 0
    if path not in _previews:
        _previews.load(path, path, "IMAGE")
    return _previews[path].icon_id


def image_source(node: bpy.types.Node) -> Path:
    if not node.image_path:
        raise ValueError("Load an image file on the Image card.")
    return Path(bpy.path.abspath(node.image_path))


def _preview_path(node: bpy.types.Node) -> str:
    return bpy.path.abspath(node.image_path) if node.image_path else ""


def _operator(
    layout: bpy.types.UILayout, idname: str, text: str, icon: str, **values: object
) -> None:
    properties = layout.operator(idname, text=text, icon=icon)
    # Blender draws an operator that is not registered as a disabled button and returns None.
    if properties is None:
        return
    for name, value in values.items():
        setattr(properties, name, value)


class CanvasCard:
    @classmethod
    def poll(cls, tree: bpy.types.NodeTree) -> bool:
        return tree.bl_idname == TREE_ID


class WF_CreateNodeImage(CanvasCard, bpy.types.Node):
    bl_idname = "WF_CreateNodeImage"
    bl_label = "Image"
    bl_icon = "IMAGE_DATA"
    bl_width_default = 260

    image_path: StringProperty(
        name="Image",
        description="Image file to turn into a 3D model",
        default="",
        subtype="FILE_PATH",
    )
    remove_background: BoolProperty(
        name="Remove background",
        description="Cut the subject out first; skipped when the image already has transparency",
        default=True,
    )

    def init(self, context: bpy.types.Context) -> None:
        self.outputs.new(WF_CreateSocketImage.bl_idname, "Image")

    def draw_buttons(self, context: bpy.types.Context, layout: bpy.types.UILayout) -> None:
        icon = thumbnail(_preview_path(self))
        if icon:
            layout.template_icon(icon_value=icon, scale=_THUMBNAIL_SCALE)
        row = layout.row(align=True)
        row.prop(self, "image_path", text="")
        _operator(
            row,
            LOAD_IMAGE_ID,
            "",
            "FILEBROWSER",
            tree_name=self.id_data.name,
            node_name=self.name,
        )
        layout.label(text="Ctrl+V pastes a copied image", icon="PASTEDOWN")
        layout.prop(self, "remove_background")


class WF_CreateNodeMesh(CanvasCard, bpy.types.Node):
    bl_idname = "WF_CreateNodeMesh"
    bl_label = "3D"
    bl_icon = "MESH_MONKEY"
    bl_width_default = 240

    final_faces: IntProperty(
        name="Final faces",
        description="Face count of the generated mesh",
        default=30_000,
        min=5_000,
        max=300_000,
        step=1_000,
    )
    target_height: FloatProperty(
        name="Height (m)",
        description="Real height of the generated mesh, standing on the ground at the 3D cursor",
        default=1.0,
        min=0.01,
        soft_max=20.0,
        subtype="DISTANCE",
        unit="LENGTH",
    )
    run_token: StringProperty(
        name="Run token",
        description="Names the generation this card started; empty when none is running",
        default="",
    )
    error: StringProperty(name="Error", description="Why the last run failed", default="")

    def init(self, context: bpy.types.Context) -> None:
        self.inputs.new(WF_CreateSocketImage.bl_idname, "Image")
        self.outputs.new(WF_CreateSocketMesh.bl_idname, "Mesh")

    def draw_buttons(self, context: bpy.types.Context, layout: bpy.types.UILayout) -> None:
        layout.prop(self, "final_faces")
        layout.prop(self, "target_height")
        job = state.job.snapshot() if state.job is not None else None
        if job is not None and job.running and self.run_token and job.tag == self.run_token:
            layout.progress(factor=job.progress, type="BAR", text=job.message)
            _operator(
                layout,
                CANCEL_ID,
                "Cancel",
                "CANCEL",
                tree_name=self.id_data.name,
                node_name=self.name,
            )
        else:
            column = layout.column()
            column.scale_y = 1.4
            column.enabled = job is None or not job.running
            _operator(
                column,
                GENERATE_ID,
                "Generate",
                "PLAY",
                tree_name=self.id_data.name,
                node_name=self.name,
            )
        if self.error:
            layout.label(text=self.error, icon="ERROR")


classes = (WF_CreateNodeImage, WF_CreateNodeMesh)
