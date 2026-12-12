from pathlib import Path

import bpy
from bpy.props import StringProperty
from bpy_extras.io_utils import ImportHelper

from ..core import contract
from ..core.framing import View, place
from ..core.images import FILE_FILTER, is_supported, reference_name
from ..services import reference


class WF_REFERENCE_OT_import_image(bpy.types.Operator, ImportHelper):
    bl_idname = "wf_reference.import_image"
    bl_label = "Import Reference Image"
    bl_description = "Load an image as a sized, non-rendering modeling reference"
    bl_options = {"REGISTER", "UNDO"}

    filter_glob: StringProperty(default=FILE_FILTER, options={"HIDDEN"})

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return context.mode == "OBJECT"

    def execute(self, context: bpy.types.Context) -> set[str]:
        path = Path(self.filepath)
        if not is_supported(path):
            self.report({"ERROR"}, f"Unsupported image type: {path.suffix or path.name}")
            return {"CANCELLED"}

        try:
            image = reference.load_image(path)
        except RuntimeError as error:
            self.report({"ERROR"}, f"Could not load image: {error}")
            return {"CANCELLED"}

        settings = context.scene.wf_reference
        placement = place(reference.pixel_size(image), settings.target_height, View(settings.view))
        collection = reference.ensure_collection(context.scene, contract.COLLECTION_NAME)
        created = reference.create_reference(
            reference_name(path), image, placement, settings.opacity, collection
        )

        for selected in context.selected_objects:
            selected.select_set(False)
        created.select_set(True)
        context.view_layer.objects.active = created

        self.report({"INFO"}, f"Reference created: {created.name}")
        return {"FINISHED"}
