# The one mesh the Retopology panel, its operators and what it draws over the view work on.
import bpy

from .properties import retopology_source


def selected_source(context: bpy.types.Context) -> bpy.types.Object:
    meshes = [obj for obj in context.selected_objects if obj.type == "MESH"]
    if not meshes:
        raise ValueError("Select a mesh first.")
    sources = {retopology_source(mesh) for mesh in meshes}
    # The parts of one mesh that was cut stand for it together.
    if len(meshes) > 1 and (len(sources) > 1 or sources & set(meshes)):
        raise ValueError(f"{len(meshes)} meshes are selected. Select only one.")
    return sources.pop()


def shown_mesh(context: bpy.types.Context) -> bpy.types.Object:
    # The one on screen: the quads, once they are made, or the original. Of a mesh that was cut the
    # quads are in parts, and only the original shows it whole.
    shown = next(obj for obj in context.selected_objects if obj.type == "MESH")
    source = retopology_source(shown)
    return source if len(source.wf_create_retopology.parts) else shown
