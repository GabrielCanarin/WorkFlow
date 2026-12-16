# The canvas shortcuts: Ctrl+V pastes a copied image on the Image card, and dragging from a card
# socket draws a wire that can add the next card. Both only poll on the canvas, so Blender's own
# node paste and drags keep working elsewhere.
import bpy

from .operators.link_drag import WF_CREATE_OT_link_drag
from .operators.paste_image import WF_CREATE_OT_paste_image

_items: list[tuple[bpy.types.KeyMap, bpy.types.KeyMapItem]] = []


def register() -> None:
    keyconfig = bpy.context.window_manager.keyconfigs.addon
    # Blender started in background mode has no add-on keyconfig.
    if keyconfig is None:
        return
    keymap = keyconfig.keymaps.new(name="Node Editor", space_type="NODE_EDITOR")
    paste = keymap.keymap_items.new(WF_CREATE_OT_paste_image.bl_idname, "V", "PRESS", ctrl=True)
    drag = keymap.keymap_items.new(WF_CREATE_OT_link_drag.bl_idname, "LEFTMOUSE", "CLICK_DRAG")
    _items.extend(((keymap, paste), (keymap, drag)))


def unregister() -> None:
    for keymap, item in _items:
        keymap.keymap_items.remove(item)
    _items.clear()
