# The canvas shortcut: Ctrl+V over the Create 3D canvas pastes a copied image on the Image card.
# The operator only polls on the canvas, so Blender's own node paste keeps working elsewhere.
import bpy

from .operators.paste_image import WF_CREATE_OT_paste_image

_items: list[tuple[bpy.types.KeyMap, bpy.types.KeyMapItem]] = []


def register() -> None:
    keyconfig = bpy.context.window_manager.keyconfigs.addon
    # Blender started in background mode has no add-on keyconfig.
    if keyconfig is None:
        return
    keymap = keyconfig.keymaps.new(name="Node Editor", space_type="NODE_EDITOR")
    item = keymap.keymap_items.new(WF_CREATE_OT_paste_image.bl_idname, "V", "PRESS", ctrl=True)
    _items.append((keymap, item))


def unregister() -> None:
    for keymap, item in _items:
        keymap.keymap_items.remove(item)
    _items.clear()
