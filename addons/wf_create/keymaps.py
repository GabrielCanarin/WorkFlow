# Ctrl+V on the canvas pastes a copied image on the Image card, and dragging from a card socket
# draws a wire that can add the next card. Over the model, the brushes of the heat map paint. Each
# polls where it belongs, so Blender's own shortcuts keep working elsewhere.
import bpy

from .operators.link_drag import WF_CREATE_OT_link_drag
from .operators.paint_heat import WF_CREATE_OT_paint_heat
from .operators.paste_image import WF_CREATE_OT_paste_image
from .operators.pick_heat_brush import WF_CREATE_OT_drop_heat_brush, WF_CREATE_OT_size_heat_brush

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
    # Before the tools of Blender, but only while a brush of the heat map is in hand.
    keymap = keyconfig.keymaps.new(name="3D View", space_type="VIEW_3D")
    for action, key, shift in (
        (WF_CREATE_OT_paint_heat, "LEFTMOUSE", False),
        (WF_CREATE_OT_paint_heat, "LEFTMOUSE", True),
        (WF_CREATE_OT_size_heat_brush, "F", False),
        (WF_CREATE_OT_drop_heat_brush, "ESC", False),
    ):
        item = keymap.keymap_items.new(action.bl_idname, key, "PRESS", shift=shift)
        _items.append((keymap, item))


def unregister() -> None:
    for keymap, item in _items:
        keymap.keymap_items.remove(item)
    _items.clear()
