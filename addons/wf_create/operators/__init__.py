import bpy

from . import (
    edit_parts,
    generate_parts,
    generate_views,
    run_flow,
    suggest_parts,
)
from .add_linked_card import WF_CREATE_OT_add_linked_card
from .aim_flow_pen import WF_CREATE_OT_aim_flow_pen
from .aim_heat_brush import WF_CREATE_OT_aim_heat_brush
from .background_downloads import WF_CREATE_OT_resume_downloads, WF_CREATE_OT_stop_downloads
from .cancel_generation import WF_CREATE_OT_cancel_generation
from .cancel_install import WF_CREATE_OT_cancel_install
from .cancel_retopology import WF_CREATE_OT_cancel_retopology
from .delete_cards import WF_CREATE_OT_delete_cards
from .draw_flow_line import WF_CREATE_OT_draw_flow_line
from .drop_brush import WF_CREATE_OT_drop_brush
from .erase_flow_lines import WF_CREATE_OT_erase_flow_lines
from .erase_heat_paint import WF_CREATE_OT_erase_heat_paint
from .flip_mirror import WF_CREATE_OT_flip_mirror
from .generate import WF_CREATE_OT_generate
from .generate_low_poly import WF_CREATE_OT_generate_low_poly
from .generate_retopology import WF_CREATE_OT_generate_retopology
from .generate_texture import WF_CREATE_OT_generate_texture
from .install_engine import WF_CREATE_OT_install_engine
from .link_drag import WF_CREATE_OT_link_drag
from .load_image import WF_CREATE_OT_load_image
from .model_folders import WF_CREATE_OT_add_model_folder, WF_CREATE_OT_remove_model_folder
from .open_canvas import WF_CREATE_OT_open_canvas, unregister_timer
from .paint_heat import WF_CREATE_OT_paint_heat
from .paste_image import WF_CREATE_OT_paste_image
from .pick_flow_tool import WF_CREATE_OT_pick_flow_tool
from .pick_heat_brush import WF_CREATE_OT_pick_heat_brush
from .remove_engine import WF_CREATE_OT_remove_engine
from .select_mesh import WF_CREATE_OT_select_mesh
from .size_heat_brush import WF_CREATE_OT_size_heat_brush
from .start_engine import WF_CREATE_OT_start_engine

classes = (
    WF_CREATE_OT_install_engine,
    WF_CREATE_OT_cancel_install,
    WF_CREATE_OT_stop_downloads,
    WF_CREATE_OT_resume_downloads,
    WF_CREATE_OT_start_engine,
    WF_CREATE_OT_remove_engine,
    WF_CREATE_OT_add_model_folder,
    WF_CREATE_OT_remove_model_folder,
    WF_CREATE_OT_load_image,
    WF_CREATE_OT_paste_image,
    WF_CREATE_OT_link_drag,
    WF_CREATE_OT_add_linked_card,
    WF_CREATE_OT_delete_cards,
    WF_CREATE_OT_select_mesh,
    WF_CREATE_OT_open_canvas,
    WF_CREATE_OT_generate,
    WF_CREATE_OT_generate_low_poly,
    WF_CREATE_OT_generate_texture,
    WF_CREATE_OT_cancel_generation,
    WF_CREATE_OT_generate_retopology,
    WF_CREATE_OT_cancel_retopology,
    WF_CREATE_OT_flip_mirror,
    WF_CREATE_OT_paint_heat,
    WF_CREATE_OT_erase_heat_paint,
    WF_CREATE_OT_pick_flow_tool,
    WF_CREATE_OT_pick_heat_brush,
    WF_CREATE_OT_aim_heat_brush,
    WF_CREATE_OT_drop_brush,
    WF_CREATE_OT_draw_flow_line,
    WF_CREATE_OT_aim_flow_pen,
    WF_CREATE_OT_erase_flow_lines,
    WF_CREATE_OT_size_heat_brush,
    *edit_parts.classes,
    *suggest_parts.classes,
    *generate_parts.classes,
    *generate_views.classes,
    *run_flow.classes,
)
_register_classes, _unregister_classes = bpy.utils.register_classes_factory(classes)


def register() -> None:
    _register_classes()
    run_flow.register()


def unregister() -> None:
    run_flow.unregister()
    unregister_timer()
    _unregister_classes()
