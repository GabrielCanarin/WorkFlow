import bpy

from .. import redraw
from .panel import WF_CREATE_PT_engine

classes = (WF_CREATE_PT_engine,)
_register_classes, _unregister_classes = bpy.utils.register_classes_factory(classes)


def register() -> None:
    _register_classes()
    redraw.register()


def unregister() -> None:
    redraw.unregister()
    _unregister_classes()
