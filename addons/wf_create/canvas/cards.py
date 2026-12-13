# The Image, 3D and Texture cards. Drawing only reads values; the operators change them.
from pathlib import Path

import bpy
import bpy.utils.previews
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from .. import state
from ..core.refine import Refiner
from ..core.texture_graph import TEXTURE_SIZES, MapKind
from .sockets import WF_CreateSocketImage, WF_CreateSocketMesh

TREE_ID = "WF_CreateTree"
GENERATE_ID = "wf_create.generate"
GENERATE_TEXTURE_ID = "wf_create.generate_texture"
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


class RunningCard(CanvasCard):
    run_token: StringProperty(
        name="Run token",
        description="Names the run this card started; empty when none is running",
        default="",
    )
    error: StringProperty(name="Error", description="Why the last run failed", default="")

    def draw_run(
        self, layout: bpy.types.UILayout, generate_id: str, blocked: str | None = None
    ) -> None:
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
            column.enabled = (job is None or not job.running) and blocked is None
            _operator(
                column,
                generate_id,
                "Generate",
                "PLAY",
                tree_name=self.id_data.name,
                node_name=self.name,
            )
        if blocked is not None:
            layout.label(text=blocked, icon="INFO")
        if self.error:
            layout.label(text=self.error, icon="ERROR")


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


class WF_CreateNodeMesh(RunningCard, bpy.types.Node):
    bl_idname = "WF_CreateNodeMesh"
    bl_label = "3D"
    bl_icon = "MESH_MONKEY"
    bl_width_default = 240

    refine: BoolProperty(
        name="Refine",
        description="Add fine detail with Hi3D or Direct3D, chosen for the object by the AI",
        default=True,
    )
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

    last_mesh: PointerProperty(
        name="Last Mesh",
        description="The newest mesh this card made, which the Texture card paints",
        type=bpy.types.Object,
    )
    last_refiner: StringProperty(
        name="Last Refiner",
        description="The refiner of this card's newest mesh, empty when it was not refined",
    )

    def init(self, context: bpy.types.Context) -> None:
        self.inputs.new(WF_CreateSocketImage.bl_idname, "Image")
        self.outputs.new(WF_CreateSocketMesh.bl_idname, "Mesh")

    def draw_buttons(self, context: bpy.types.Context, layout: bpy.types.UILayout) -> None:
        layout.prop(self, "refine")
        if not self.refine:
            layout.prop(self, "final_faces")
        layout.prop(self, "target_height")
        if self.last_refiner in Refiner:
            layout.label(text=f"Refined with {Refiner(self.last_refiner).label}", icon="MODIFIER")
        self.draw_run(layout, GENERATE_ID)


class WF_CreateNodeTexture(RunningCard, bpy.types.Node):
    bl_idname = "WF_CreateNodeTexture"
    bl_label = "Texture"
    bl_icon = "TEXTURE"
    bl_width_default = 240

    size: EnumProperty(
        name="Size",
        description="Width and height of each texture map, in pixels",
        items=tuple(
            (str(size), f"{size // 1024}K", f"{size} x {size} pixels") for size in TEXTURE_SIZES
        ),
        default="2048",
    )
    map_color: BoolProperty(name="Color", description="Paint the base color", default=True)
    map_metal: BoolProperty(name="Metal", description="Paint where it is metal", default=True)
    map_roughness: BoolProperty(
        name="Roughness", description="Paint how rough or shiny it is", default=True
    )
    map_ao: BoolProperty(
        name="AO", description="Bake ambient occlusion from the mesh shape", default=True
    )

    def init(self, context: bpy.types.Context) -> None:
        self.inputs.new(WF_CreateSocketMesh.bl_idname, "Mesh")

    def maps(self) -> frozenset[MapKind]:
        ticked = {
            MapKind.COLOR: self.map_color,
            MapKind.METAL: self.map_metal,
            MapKind.ROUGHNESS: self.map_roughness,
            MapKind.AO: self.map_ao,
        }
        return frozenset(kind for kind, on in ticked.items() if on)

    def draw_buttons(self, context: bpy.types.Context, layout: bpy.types.UILayout) -> None:
        layout.prop(self, "size", expand=True)
        row = layout.row(align=True)
        row.prop(self, "map_color", toggle=True)
        row.prop(self, "map_metal", toggle=True)
        row = layout.row(align=True)
        row.prop(self, "map_roughness", toggle=True)
        row.prop(self, "map_ao", toggle=True)
        target = card_mesh(self)
        if target is not None:
            layout.label(text=target.name, icon="MESH_DATA")
        self.draw_run(layout, GENERATE_TEXTURE_ID, texture_blocked(self, target))


def upstream[N: bpy.types.Node](card: bpy.types.Node, kind: type[N]) -> N | None:
    # The card wired into this card's first input, when it is of the given kind.
    links = card.inputs[0].links if card.inputs else ()
    source = links[0].from_node if links else None
    return source if isinstance(source, kind) else None


def wired_image(card: WF_CreateNodeMesh) -> WF_CreateNodeImage:
    image = upstream(card, WF_CreateNodeImage)
    if image is None:
        raise ValueError("Connect an Image card to the 3D card.")
    return image


def card_mesh(card: WF_CreateNodeTexture) -> bpy.types.Object | None:
    # The newest mesh of the 3D card wired into this card, while it is still in a scene.
    source = upstream(card, WF_CreateNodeMesh)
    obj = source.last_mesh if source is not None else None
    if obj is None or obj.type != "MESH" or not obj.users_scene:
        return None
    return obj


def texture_blocked(card: WF_CreateNodeTexture, obj: bpy.types.Object | None) -> str | None:
    # Why Generate is locked for the card's mesh (from card_mesh), or None when it can run.
    if not card.maps():
        return "Tick at least one map to make."
    if obj is None:
        return "Generate a mesh on the wired 3D card first."
    if obj.mode != "OBJECT":
        return "Leave Edit Mode to paint the mesh."
    if not obj.data.uv_layers:
        # The engine unwraps it and its mesh is replaced, which a shared or rigged mesh cannot take.
        if obj.data.users > 1:
            return "The mesh is shared with other objects; make it single user to paint it."
        if obj.data.shape_keys is not None or obj.vertex_groups:
            return "The mesh has shape keys or vertex groups; give it a UV map to paint it."
    return None


classes = (WF_CreateNodeImage, WF_CreateNodeMesh, WF_CreateNodeTexture)
