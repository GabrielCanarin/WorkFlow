from pathlib import Path

import bpy
from bpy.props import StringProperty
from bpy_extras.io_utils import ImportHelper

from ..canvas.cards import WF_CreateNodeImage
from ..core.sources import FILE_FILTER, ImageSource, is_supported


def _context_card(context: bpy.types.Context) -> bpy.types.Node | None:
    node = getattr(context, "node", None) or getattr(context, "active_node", None)
    return node if isinstance(node, WF_CreateNodeImage) else None


class WF_CREATE_OT_load_image(bpy.types.Operator, ImportHelper):
    bl_idname = "wf_create.load_image"
    bl_label = "Load Image"
    bl_description = "Load an image file on the Image card"
    bl_options = {"REGISTER", "UNDO"}

    filter_glob: StringProperty(default=FILE_FILTER, options={"HIDDEN"})
    tree_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    node_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        # The file browser runs later without the card in its context, so remember it by name.
        card = _context_card(context)
        if card is not None and not self.node_name:
            self.tree_name = card.id_data.name
            self.node_name = card.name
        return super().invoke(context, event)

    def execute(self, context: bpy.types.Context) -> set[str]:
        card = self._card(context)
        if card is None:
            self.report({"ERROR"}, "Select an Image card on the Create 3D canvas first.")
            return {"CANCELLED"}
        path = Path(self.filepath)
        if not is_supported(path):
            self.report({"ERROR"}, f"Unsupported image type: {path.suffix or path.name}")
            return {"CANCELLED"}

        card.image_path = str(path)
        card.source = ImageSource.FILE.value
        self.report({"INFO"}, f"Image loaded: {path.name}")
        return {"FINISHED"}

    def _card(self, context: bpy.types.Context) -> bpy.types.Node | None:
        if not self.node_name:
            return _context_card(context)
        tree = context.blend_data.node_groups.get(self.tree_name)
        node = tree.nodes.get(self.node_name) if tree is not None else None
        return node if isinstance(node, WF_CreateNodeImage) else None
