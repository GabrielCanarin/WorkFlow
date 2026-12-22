import bpy

from . import add_menu, flow_bar, mirror_line
from .panel import WF_CREATE_PT_engine
from .retopology_panel import WF_CREATE_PT_retopology

classes = (WF_CREATE_PT_engine, WF_CREATE_PT_retopology)
_register_classes, _unregister_classes = bpy.utils.register_classes_factory(classes)


def register() -> None:
    _register_classes()
    add_menu.register()
    flow_bar.register()
    mirror_line.register()


def unregister() -> None:
    mirror_line.unregister()
    flow_bar.unregister()
    add_menu.unregister()
    _unregister_classes()
