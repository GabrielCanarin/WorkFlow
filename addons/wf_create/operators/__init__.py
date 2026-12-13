import bpy

from .background_downloads import WF_CREATE_OT_resume_downloads, WF_CREATE_OT_stop_downloads
from .cancel_install import WF_CREATE_OT_cancel_install
from .install_engine import WF_CREATE_OT_install_engine
from .load_image import WF_CREATE_OT_load_image
from .model_folders import WF_CREATE_OT_add_model_folder, WF_CREATE_OT_remove_model_folder
from .open_canvas import WF_CREATE_OT_open_canvas
from .remove_engine import WF_CREATE_OT_remove_engine
from .start_engine import WF_CREATE_OT_start_engine

classes = (
    WF_CREATE_OT_install_engine,
    WF_CREATE_OT_cancel_install,
    WF_CREATE_OT_stop_downloads,
    WF_CREATE_OT_resume_downloads,
    WF_CREATE_OT_start_engine,
    WF_CREATE_OT_remove_engine,
    WF_CREATE_OT_add_model_folder,
    WF_CREATE_OT_remove_model_folder,
    WF_CREATE_OT_load_image,
    WF_CREATE_OT_open_canvas,
)
register, unregister = bpy.utils.register_classes_factory(classes)
