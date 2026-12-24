import uuid

import bpy
from bpy.props import StringProperty

from .. import state
from ..canvas.cards import WF_CreateNodeImage
from ..canvas.tree import find_card, open_tree, paste_card
from ..core.engine_location import pasted_image_path
from ..services.pasted_image import save_pasted_image

NO_IMAGE = "Copy an image first, then press Ctrl+V on the canvas."


def _clipboard_paste(context: bpy.types.Context, area: bpy.types.Area) -> None:
    region = next(region for region in area.regions if region.type == "WINDOW")
    with context.temp_override(area=area, region=region):
        bpy.ops.image.clipboard_paste()


def paste_from_clipboard(context: bpy.types.Context) -> bpy.types.Image | None:
    # Blender only pastes clipboard images in the Image Editor, so the canvas area becomes one for
    # this call and turns back before any redraw. The new image is the one that was not there.
    area = context.area
    ui_type = area.ui_type
    tree = area.spaces.active.node_tree
    before = {image.name for image in context.blend_data.images}
    area.ui_type = "IMAGE_EDITOR"
    try:
        _clipboard_paste(context, area)
    except RuntimeError:
        return None
    finally:
        area.ui_type = ui_type
        area.spaces.active.node_tree = tree
    return next(
        (image for image in context.blend_data.images if image.name not in before),
        None,
    )


class WF_CREATE_OT_paste_image(bpy.types.Operator):
    bl_idname = "wf_create.paste_image"
    bl_label = "Paste Image"
    bl_description = "Paste the image copied to the clipboard on the Image card"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    node_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        tree = open_tree(context)
        return tree is not None and paste_card(tree) is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        # The Paste button on a card names it; Ctrl+V pastes on the active card.
        card = find_card(context.blend_data, self.tree_name, self.node_name, WF_CreateNodeImage)
        card = card or paste_card(open_tree(context))
        image = paste_from_clipboard(context)
        if image is None:
            self.report({"WARNING"}, NO_IMAGE)
            return {"CANCELLED"}

        target = pasted_image_path(state.engine_root(), f"pasted_{uuid.uuid4().hex[:8]}")
        try:
            path = save_pasted_image(image, target)
        except (OSError, RuntimeError) as error:
            self.report({"ERROR"}, f"Could not save the pasted image to {target}: {error}")
            return {"CANCELLED"}

        card.image_path = str(path)
        self.report({"INFO"}, f"Image pasted: {path.name}")
        return {"FINISHED"}
