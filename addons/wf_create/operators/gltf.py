# The glTF importer and exporter exist only as operators; these are the add-on's only bpy.ops calls
# for meshes. Imports leave nothing behind but the new objects; exports restore the selection.
from pathlib import Path

import bpy

from ..services.importer import discard_collections, discard_imported


def import_glb(
    context: bpy.types.Context, path: Path, scene: bpy.types.Scene, *, merge_vertices: bool = False
) -> list[bpy.types.Object]:
    before = set(context.blend_data.objects)
    collections = set(context.blend_data.collections)
    window = next((item for item in context.window_manager.windows if item.scene == scene), None)
    view_layer = window.view_layer if window is not None else scene.view_layers[0]
    override = {"scene": scene, "view_layer": view_layer, "collection": scene.collection}
    if window is not None:
        override["window"] = window
    try:
        with context.temp_override(**override):
            bpy.ops.import_scene.gltf(
                filepath=str(path),
                import_scene_as_collection=False,
                merge_vertices=merge_vertices,
                # The engine writes no normals, and flat shading shows every tiny face as grain.
                import_shading="SMOOTH",
            )
    except RuntimeError as error:
        discard_imported([obj for obj in context.blend_data.objects if obj not in before])
        raise RuntimeError(f"Could not import the engine's mesh {path.name}: {error}") from error
    finally:
        # Only collections the importer made go; the add-on's own are created by the caller.
        discard_collections(
            [item for item in context.blend_data.collections if item not in collections]
        )
    return [obj for obj in context.blend_data.objects if obj not in before]


def export_glb(context: bpy.types.Context, obj: bpy.types.Object, path: Path) -> None:
    # Writes one object, with its UVs and without materials; the exporter works on the selection.
    view_layer = context.view_layer
    selected = list(context.selected_objects)
    active = view_layer.objects.active
    try:
        for item in selected:
            item.select_set(False)
        obj.select_set(True)
        view_layer.objects.active = obj
        path.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.export_scene.gltf(
            filepath=str(path),
            use_selection=True,
            export_format="GLB",
            export_materials="NONE",
            export_yup=True,
            export_texcoords=True,
            export_normals=True,
            export_animations=False,
            export_skins=False,
            export_morph=False,
            export_apply=False,
        )
    finally:
        obj.select_set(False)
        for item in selected:
            if item.name in view_layer.objects:
                item.select_set(True)
        view_layer.objects.active = active
