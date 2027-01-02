import bpy

from . import add_menu, brush_cursor, flow_bar, flow_view, heat_view, mirror_view, parts_view
from .panel import WF_CREATE_PT_engine
from .retopology_panel import WF_CREATE_PT_retopology

classes = (WF_CREATE_PT_engine, WF_CREATE_PT_retopology)
_register_classes, _unregister_classes = bpy.utils.register_classes_factory(classes)


def register() -> None:
    _register_classes()
    add_menu.register()
    flow_bar.register()
    heat_view.register()
    mirror_view.register()
    # The lines over the tints.
    parts_view.register()
    flow_view.register()
    brush_cursor.register()


def unregister() -> None:
    brush_cursor.unregister()
    flow_view.unregister()
    parts_view.unregister()
    mirror_view.unregister()
    heat_view.unregister()
    flow_bar.unregister()
    add_menu.unregister()
    _unregister_classes()
