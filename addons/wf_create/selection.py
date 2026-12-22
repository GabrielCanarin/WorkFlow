# The one mesh the Retopology panel, its operators and what it draws over the view work on.
import bpy

from .properties import retopology_source


def selected_source(context: bpy.types.Context) -> bpy.types.Object:
    meshes = [obj for obj in context.selected_objects if obj.type == "MESH"]
    if not meshes:
        raise ValueError("Select a mesh first.")
    if len(meshes) > 1:
        raise ValueError(f"{len(meshes)} meshes are selected. Select only one.")
    return retopology_source(meshes[0])


def shown_mesh(context: bpy.types.Context) -> bpy.types.Object:
    # The one on screen: the quads, once they are made, or the original.
    return next(obj for obj in context.selected_objects if obj.type == "MESH")
