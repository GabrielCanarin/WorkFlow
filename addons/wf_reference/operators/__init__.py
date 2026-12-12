import bpy

from .import_image import WF_REFERENCE_OT_import_image

classes = (WF_REFERENCE_OT_import_image,)
register, unregister = bpy.utils.register_classes_factory(classes)
