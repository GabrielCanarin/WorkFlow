import bpy

from .panel import WF_CREATE_PT_engine

classes = (WF_CREATE_PT_engine,)
register, unregister = bpy.utils.register_classes_factory(classes)
