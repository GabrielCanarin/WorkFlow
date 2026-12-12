import bpy

from ..operators.import_image import WF_REFERENCE_OT_import_image


class WF_REFERENCE_PT_main(bpy.types.Panel):
    bl_label = "Reference"
    bl_idname = "WF_REFERENCE_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "WorkFlow"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False

        settings = context.scene.wf_reference
        layout.prop(settings, "view")
        layout.prop(settings, "target_height")
        layout.prop(settings, "opacity")
        layout.operator(WF_REFERENCE_OT_import_image.bl_idname, icon="IMAGE_REFERENCE")
