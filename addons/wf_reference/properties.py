import bpy
from bpy.props import EnumProperty, FloatProperty, PointerProperty

from .core.framing import View

VIEW_ITEMS = (
    (View.FRONT.value, "Front", "Stand the image facing the front view"),
    (View.SIDE.value, "Side", "Stand the image facing the side view"),
    (View.TOP.value, "Top", "Lay the image flat for the top view"),
)


class WF_REFERENCE_PG_settings(bpy.types.PropertyGroup):
    target_height: FloatProperty(
        name="Height",
        description="Real-world height the reference image represents",
        default=2.0,
        min=0.001,
        soft_max=100.0,
        unit="LENGTH",
    )
    opacity: FloatProperty(
        name="Opacity",
        description="Viewport opacity of the reference image",
        default=0.5,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
    )
    view: EnumProperty(
        name="View",
        description="Which orthographic view the reference faces",
        items=VIEW_ITEMS,
        default=View.FRONT.value,
    )


classes = (WF_REFERENCE_PG_settings,)
_register_classes, _unregister_classes = bpy.utils.register_classes_factory(classes)


def register() -> None:
    _register_classes()
    bpy.types.Scene.wf_reference = PointerProperty(type=WF_REFERENCE_PG_settings)


def unregister() -> None:
    del bpy.types.Scene.wf_reference
    _unregister_classes()
