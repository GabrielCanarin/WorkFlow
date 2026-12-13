import bpy

from .background_downloads import WF_CREATE_OT_resume_downloads, WF_CREATE_OT_stop_downloads
from .cancel_install import WF_CREATE_OT_cancel_install
from .install_engine import WF_CREATE_OT_install_engine
from .model_folders import WF_CREATE_OT_add_model_folder, WF_CREATE_OT_remove_model_folder
from .remove_engine import WF_CREATE_OT_remove_engine
from .start_engine import WF_CREATE_OT_start_engine
from .stop_engine import WF_CREATE_OT_stop_engine

classes = (
    WF_CREATE_OT_install_engine,
    WF_CREATE_OT_cancel_install,
    WF_CREATE_OT_stop_downloads,
    WF_CREATE_OT_resume_downloads,
    WF_CREATE_OT_start_engine,
    WF_CREATE_OT_stop_engine,
    WF_CREATE_OT_remove_engine,
    WF_CREATE_OT_add_model_folder,
    WF_CREATE_OT_remove_model_folder,
)
register, unregister = bpy.utils.register_classes_factory(classes)
