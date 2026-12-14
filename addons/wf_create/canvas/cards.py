# The Image, Parts, Part, 3D and Texture cards. Drawing only reads values; the operators change
# them.
import uuid
from pathlib import Path

import bpy
import bpy.utils.previews
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from .. import state
from ..core.marking import part_color
from ..core.parts_graph import MAX_VARIATIONS
from ..core.refine import REFINER_KEY, Refiner
from ..core.texture_graph import TEXTURE_SIZES, MapKind
from .sockets import WF_CreateSocketImage, WF_CreateSocketMesh, WF_CreateSocketParts

TREE_ID = "WF_CreateTree"
GENERATE_ID = "wf_create.generate"
GENERATE_TEXTURE_ID = "wf_create.generate_texture"
CANCEL_ID = "wf_create.cancel_generation"
LOAD_IMAGE_ID = "wf_create.load_image"
SUGGEST_PARTS_ID = "wf_create.suggest_parts"
ADD_PART_ID = "wf_create.add_part"
REMOVE_PART_ID = "wf_create.remove_part"
GENERATE_PARTS_ID = "wf_create.generate_parts"
MARK_PARTS_ID = "wf_create.mark_parts"
PICK_PART_ID = "wf_create.pick_part"
CLEAR_POINTS_ID = "wf_create.clear_part_points"
CHOOSE_PART_IMAGE_ID = "wf_create.choose_part_image"
REDO_PART_ID = "wf_create.redo_part"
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
    # 0 when the file is missing; a loaded preview skips the file check on later redraws.
    if _previews is None or not path:
        return 0
    if path not in _previews:
        if not Path(path).is_file():
            return 0
        _previews.load(path, path, "IMAGE")
    return _previews[path].icon_id


def image_source(node: bpy.types.Node) -> Path:
    if isinstance(node, WF_CreateNodePart):
        chosen = node.chosen_path()
        if not chosen:
            raise ValueError(f"Generate the {node.part or 'part'} on its Part card first.")
        return Path(chosen)
    if not node.image_path:
        raise ValueError("Load an image file on the Image card.")
    return Path(bpy.path.abspath(node.image_path))


def removes_background(node: bpy.types.Node) -> bool:
    # Part images are drawn on white, so their background always has to go.
    return node.remove_background if isinstance(node, WF_CreateNodeImage) else True


def _preview_path(node: bpy.types.Node) -> str:
    return bpy.path.abspath(node.image_path) if node.image_path else ""


def _operator(
    layout: bpy.types.UILayout,
    idname: str,
    text: str,
    icon: str,
    depress: bool = False,
    **values: object,
) -> None:
    properties = layout.operator(idname, text=text, icon=icon, depress=depress)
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

    def running_here(self) -> bool:
        job = state.job.snapshot() if state.job is not None else None
        return (
            job is not None and job.running and bool(self.run_token) and job.tag == self.run_token
        )

    def draw_run(
        self,
        layout: bpy.types.UILayout,
        generate_id: str,
        blocked: str | None = None,
        text: str = "Generate",
    ) -> None:
        job = state.job.snapshot() if state.job is not None else None
        if self.running_here():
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
                text,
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


class WF_CREATE_PG_part_point(bpy.types.PropertyGroup):
    x: IntProperty(name="X", description="Pixels from the image's left edge", min=0)
    y: IntProperty(name="Y", description="Pixels from the image's top edge", min=0)


def _row_edited(item: bpy.types.PropertyGroup, context: bpy.types.Context) -> None:
    item.suggested = False


class WF_CREATE_PG_part(bpy.types.PropertyGroup):
    name: StringProperty(
        name="Part",
        description="What to cut out, in English (for example hat, dress, wheel)",
        default="",
        update=_row_edited,
    )
    use: BoolProperty(name="Use", description="Generate this part", default=True)
    color: FloatVectorProperty(
        name="Color",
        description="Colour of this part's points on the marking image",
        subtype="COLOR_GAMMA",
        size=3,
        min=0.0,
        max=1.0,
        default=(1.0, 1.0, 1.0),
    )
    points: CollectionProperty(type=WF_CREATE_PG_part_point)
    card: StringProperty(
        name="Part card", description="Id of the Part card this row fills", default=""
    )
    suggested: BoolProperty(
        name="Suggested",
        description="The AI wrote this row and nobody changed it; Suggest Parts may replace it",
        default=False,
    )


class WF_CREATE_PG_part_image(bpy.types.PropertyGroup):
    path: StringProperty(name="Image", default="", subtype="FILE_PATH")


class WF_CreateNodeParts(RunningCard, bpy.types.Node):
    bl_idname = "WF_CreateNodeParts"
    bl_label = "Parts"
    bl_icon = "MOD_EXPLODE"
    bl_width_default = 340

    items: CollectionProperty(type=WF_CREATE_PG_part)
    variations: IntProperty(
        name="Variations",
        description="How many versions of each part the AI draws for you to choose from",
        default=2,
        min=1,
        max=MAX_VARIATIONS,
    )
    mark: BoolProperty(
        name="Mark on Image",
        description="Click points on a copy of the image to show where each part is",
        default=False,
    )
    active_part: IntProperty(
        name="Marking",
        description="The part that new points go to",
        default=0,
        min=0,
    )

    def init(self, context: bpy.types.Context) -> None:
        self.inputs.new(WF_CreateSocketImage.bl_idname, "Image")
        self.outputs.new(WF_CreateSocketParts.bl_idname, "Parts")

    def copy(self, node: bpy.types.Node) -> None:
        # A duplicated Parts card makes Part cards of its own instead of taking over these.
        for item in self.items:
            item.card = ""
        self.run_token = ""

    def add_part(self, name: str = "") -> bpy.types.PropertyGroup:
        item = self.items.add()
        item.name = name
        item.color = part_color(len(self.items) - 1)
        return item

    def chosen_rows(self) -> list[int]:
        return [index for index, item in enumerate(self.items) if item.use and item.name.strip()]

    def draw_buttons(self, context: bpy.types.Context, layout: bpy.types.UILayout) -> None:
        busy = state.job_running()
        names = {"tree_name": self.id_data.name, "node_name": self.name}
        source = upstream_image(self)
        if source is None:
            layout.label(text="Connect an Image card", icon="INFO")
        row = layout.row()
        row.enabled = source is not None and not busy
        _operator(
            row,
            SUGGEST_PARTS_ID,
            "Suggest Parts Again" if len(self.items) else "Suggest Parts",
            "LIGHT",
            **names,
        )
        column = layout.column(align=True)
        for index, item in enumerate(self.items):
            self._draw_row(column, index, item, busy or source is None, names)
        _operator(layout, ADD_PART_ID, "Add Part", "ADD", **names)
        row = layout.row(align=True)
        row.prop(self, "mark", toggle=True, icon="RESTRICT_SELECT_OFF")
        if self.mark:
            sub = row.row(align=True)
            sub.enabled = source is not None
            _operator(sub, MARK_PARTS_ID, "Open Image", "IMAGE_DATA", **names)
        layout.prop(self, "variations")
        count = len(self.chosen_rows())
        blocked = "Connect an Image card." if source is None else None
        if blocked is None and not count:
            blocked = "Add or tick at least one part."
        text = f"Generate {count} Part{'s' if count != 1 else ''}" if count else "Generate Parts"
        self.draw_run(layout, GENERATE_PARTS_ID, blocked, text)

    def _draw_row(
        self,
        layout: bpy.types.UILayout,
        index: int,
        item: bpy.types.PropertyGroup,
        locked: bool,
        names: dict[str, str],
    ) -> None:
        line = layout.row(align=True)
        line.prop(item, "use", text="")
        if self.mark:
            swatch = line.row(align=True)
            swatch.ui_units_x = 1.2
            swatch.prop(item, "color", text="")
        name = line.row(align=True)
        name.active = item.use
        name.prop(item, "name", text="")
        if self.mark:
            picked = index == self.active_part
            icon = "RADIOBUT_ON" if picked else "RADIOBUT_OFF"
            _operator(line, PICK_PART_ID, str(len(item.points)), icon, picked, index=index, **names)
            if len(item.points):
                _indexed(line, CLEAR_POINTS_ID, "", "BRUSH_DATA", index, **names)
        one = line.row(align=True)
        one.enabled = not locked and bool(item.name.strip())
        _indexed(one, GENERATE_PARTS_ID, "", "PLAY", index, **names)
        remove = line.row(align=True)
        remove.enabled = not self.running_here()
        _indexed(remove, REMOVE_PART_ID, "", "X", index, **names)


class WF_CreateNodePart(RunningCard, bpy.types.Node):
    bl_idname = "WF_CreateNodePart"
    bl_label = "Part"
    bl_icon = "IMAGE_PLANE"
    bl_width_default = 320

    part: StringProperty(name="Part", description="The part these images show", default="")
    uid: StringProperty(
        name="Id", description="Names this card for its Parts row, whatever its label", default=""
    )
    images: CollectionProperty(type=WF_CREATE_PG_part_image)
    chosen: IntProperty(
        name="Chosen", description="The variation sent on to the next card", default=0, min=0
    )

    def init(self, context: bpy.types.Context) -> None:
        self.uid = uuid.uuid4().hex
        self.inputs.new(WF_CreateSocketParts.bl_idname, "Parts")
        self.outputs.new(WF_CreateSocketImage.bl_idname, "Image")

    def copy(self, node: bpy.types.Node) -> None:
        self.uid = uuid.uuid4().hex
        self.run_token = ""

    def draw_label(self) -> str:
        return self.part or "Part"

    def chosen_path(self) -> str:
        if 0 <= self.chosen < len(self.images):
            return self.images[self.chosen].path
        return ""

    def draw_buttons(self, context: bpy.types.Context, layout: bpy.types.UILayout) -> None:
        names = {"tree_name": self.id_data.name, "node_name": self.name}
        locked = state.job_running()
        columns = 2 if len(self.images) > 1 else 1
        grid = layout.grid_flow(row_major=True, columns=columns, even_columns=True, align=False)
        scale = max(4.0, self.width / (24.0 * columns))
        for index, item in enumerate(self.images):
            column = grid.column(align=True)
            icon = thumbnail(item.path)
            if icon:
                column.template_icon(icon_value=icon, scale=scale)
            else:
                column.label(text="Missing file", icon="ERROR")
            row = column.row(align=True)
            chosen = index == self.chosen
            _operator(
                row,
                CHOOSE_PART_IMAGE_ID,
                "Chosen" if chosen else "Choose",
                "CHECKMARK" if chosen else "NONE",
                chosen,
                index=index,
                **names,
            )
            redo = row.row(align=True)
            redo.enabled = not locked
            _indexed(redo, REDO_PART_ID, "", "FILE_REFRESH", index, **names)
        if not len(self.images):
            layout.label(text="Generate it on the Parts card", icon="INFO")
        self.draw_run(
            layout, REDO_PART_ID, part_blocked(self), "Redo All" if len(self.images) else "Generate"
        )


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

    def init(self, context: bpy.types.Context) -> None:
        self.inputs.new(WF_CreateSocketImage.bl_idname, "Image")
        self.outputs.new(WF_CreateSocketMesh.bl_idname, "Mesh")

    def draw_buttons(self, context: bpy.types.Context, layout: bpy.types.UILayout) -> None:
        layout.prop(self, "refine")
        if not self.refine:
            layout.prop(self, "final_faces")
        layout.prop(self, "target_height")
        refiner = self.last_mesh.get(REFINER_KEY) if self.last_mesh is not None else None
        if refiner in Refiner:
            layout.label(text=f"Refined with {Refiner(refiner).label}", icon="MODIFIER")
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


def upstream_image(card: bpy.types.Node) -> bpy.types.Node | None:
    # The Image or Part card wired into this card's first input.
    return upstream(card, WF_CreateNodeImage) or upstream(card, WF_CreateNodePart)


def wired_image(card: bpy.types.Node) -> bpy.types.Node:
    image = upstream_image(card)
    if image is None:
        raise ValueError(f"Connect an Image card (or a Part card) to the {card.bl_label} card.")
    return image


def parts_row(card: WF_CreateNodePart) -> tuple[WF_CreateNodeParts, int] | None:
    # The Parts card and the row that made this Part card.
    parts = upstream(card, WF_CreateNodeParts)
    if parts is None:
        return None
    index = next((i for i, item in enumerate(parts.items) if item.card == card.uid), None)
    return None if index is None else (parts, index)


def part_blocked(card: WF_CreateNodePart) -> str | None:
    found = parts_row(card)
    if found is None:
        return "Wire it from the Parts card that made it."
    parts, index = found
    if upstream_image(parts) is None:
        return "Connect an Image card to the Parts card."
    if not parts.items[index].name.strip():
        return "Give the part a name on the Parts card."
    return None


def _indexed(
    layout: bpy.types.UILayout, idname: str, text: str, icon: str, index: int, **names: str
) -> None:
    _operator(layout, idname, text, icon, index=index, **names)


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


classes = (
    WF_CREATE_PG_part_point,
    WF_CREATE_PG_part,
    WF_CREATE_PG_part_image,
    WF_CreateNodeImage,
    WF_CreateNodeParts,
    WF_CreateNodePart,
    WF_CreateNodeMesh,
    WF_CreateNodeTexture,
)
