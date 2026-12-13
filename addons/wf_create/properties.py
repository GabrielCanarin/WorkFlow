import bpy
from bpy.props import PointerProperty


class WF_CREATE_PG_settings(bpy.types.PropertyGroup):
    pass


classes = (WF_CREATE_PG_settings,)
_register_classes, _unregister_classes = bpy.utils.register_classes_factory(classes)


def register() -> None:
    _register_classes()
    bpy.types.Scene.wf_create = PointerProperty(type=WF_CREATE_PG_settings)


def unregister() -> None:
    del bpy.types.Scene.wf_create
    _unregister_classes()
