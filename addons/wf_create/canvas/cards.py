# The Image and 3D cards of the canvas. Drawing only reads values; the operators change them.
from pathlib import Path

import bpy
import bpy.utils.previews
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from .. import state
from ..core import contract
from ..core.scale import reference_height
from ..core.sources import ImageSource
from .sockets import WF_CreateSocketImage, WF_CreateSocketMesh

TREE_ID = "WF_CreateTree"
GENERATE_ID = "wf_create.generate"
CANCEL_ID = "wf_create.cancel_generation"
PICK_VERSION_ID = "wf_create.pick_version"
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


def previews_loaded() -> bool:
    return _previews is not None and len(_previews) > 0


def thumbnail(path: str) -> int:
    if _previews is None or not path:
        return 0
    if path not in _previews:
        _previews.load(path, path, "IMAGE")
    return _previews[path].icon_id


def is_reference(node: bpy.types.Node, obj: bpy.types.Object) -> bool:
    return (
        obj.type == "EMPTY"
        and obj.empty_display_type == "IMAGE"
        and obj.data is not None
        and obj.get(contract.STAGE_KEY) == contract.REFERENCE_STAGE
    )


def _image_file(image: bpy.types.Image) -> Path:
    return Path(bpy.path.abspath(image.filepath, library=image.library))


def image_source(node: bpy.types.Node) -> tuple[Path, float | None, float]:
    if node.source == ImageSource.FILE:
        if not node.image_path:
            raise ValueError("Load an image file on the Image card.")
        return Path(bpy.path.abspath(node.image_path)), None, node.height

    reference = node.reference
    if reference is None or not is_reference(node, reference):
        raise ValueError("Pick a stage 1 reference or load an image file on the Image card.")
    image = reference.data
    width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError(f"Could not read the reference image {image.filepath!r}.")
    height_axis = reference.matrix_world.col[1].xyz.length
    measured = reference_height(reference.empty_display_size, width / height, height_axis)
    return _image_file(image), measured, node.height


def _preview_path(node: bpy.types.Node) -> str:
    if node.source == ImageSource.FILE:
        return bpy.path.abspath(node.image_path) if node.image_path else ""
    if node.reference is None or node.reference.data is None:
        return ""
    return str(_image_file(node.reference.data))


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

    source: EnumProperty(
        name="Source",
        description="Use a stage 1 reference from the scene or load an image file",
        items=(
            (ImageSource.REFERENCE.value, "Reference", "A stage 1 reference in the scene"),
            (ImageSource.FILE.value, "File", "An image file on disk"),
        ),
        default=ImageSource.REFERENCE.value,
    )
    reference: PointerProperty(
        name="Reference",
        description="Stage 1 reference whose image and real height are used",
        type=bpy.types.Object,
        poll=is_reference,
    )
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
    height: FloatProperty(
        name="Height (m)",
        description="Real height of the subject, used when there is no stage 1 reference",
        default=1.8,
        min=0.01,
        soft_max=20.0,
        subtype="DISTANCE",
        unit="LENGTH",
    )

    def init(self, context: bpy.types.Context) -> None:
        self.outputs.new(WF_CreateSocketImage.bl_idname, "Image")

    def draw_buttons(self, context: bpy.types.Context, layout: bpy.types.UILayout) -> None:
        icon = thumbnail(_preview_path(self))
        if icon:
            layout.template_icon(icon_value=icon, scale=_THUMBNAIL_SCALE)
        layout.row(align=True).prop(self, "source", expand=True)
        if self.source == ImageSource.REFERENCE:
            layout.prop(self, "reference", text="")
        else:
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
        layout.prop(self, "remove_background")
        if self.source == ImageSource.FILE:
            layout.prop(self, "height")


class WF_CREATE_PG_version(bpy.types.PropertyGroup):
    version: IntProperty(name="Version", description="Version number", default=1, min=1)
    object: PointerProperty(
        name="Object", description="Mesh object of this version", type=bpy.types.Object
    )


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
    versions: CollectionProperty(type=WF_CREATE_PG_version)
    chosen: IntProperty(
        name="Chosen",
        description="Version shown in the scene; the others stay hidden",
        default=0,
        min=0,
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
        job = state.job.snapshot() if state.job is not None else None
        if state.generation_running(self.run_token):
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
        if self.versions:
            row = layout.row(align=True)
            for entry in self.versions:
                properties = row.operator(
                    PICK_VERSION_ID, text=f"v{entry.version}", depress=entry.version == self.chosen
                )
                if properties is not None:
                    properties.tree_name = self.id_data.name
                    properties.node_name = self.name
                    properties.version = entry.version
        if self.error:
            layout.label(text=self.error, icon="ERROR")


classes = (WF_CREATE_PG_version, WF_CreateNodeImage, WF_CreateNodeMesh)
