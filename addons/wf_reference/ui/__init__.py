import bpy

from .panel import WF_REFERENCE_PT_main

classes = (WF_REFERENCE_PT_main,)
register, unregister = bpy.utils.register_classes_factory(classes)
