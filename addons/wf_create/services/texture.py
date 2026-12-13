# Puts a generated texture on a mesh object: a centred copy of the mesh for export, the swap to the
# engine's UV-unwrapped mesh, the map images beside the .blend (packed when it was never saved),
# and one PBR material. The object keeps its name, transform, collections and contract keys.
import hashlib
import shutil
import uuid
from pathlib import Path

import bpy
import numpy
from mathutils import Matrix, Vector

from ..core.texture_files import map_file_name, material_name, texture_folder
from ..core.texture_graph import MapKind

GLTF_OUTPUT_GROUP = "glTF Material Output"
OCCLUSION_SOCKET = "Occlusion"
OWNER_KEY = "wf_texture"
PAINT_ID_KEY = "wf_paint_id"
_NON_COLOR = frozenset({MapKind.METAL, MapKind.ROUGHNESS, MapKind.AO})
_BSDF_INPUTS = {
    MapKind.COLOR: "Base Color",
    MapKind.METAL: "Metallic",
    MapKind.ROUGHNESS: "Roughness",
}


def export_copy(obj: bpy.types.Object, scene: bpy.types.Scene) -> tuple[bpy.types.Object, Vector]:
    # The copy holds the base mesh, before modifiers, in the object's own space, centred on its
    # bounds and without materials: the painting cameras frame it, the swap maps back, and the
    # modifiers still run once on the painted mesh.
    mesh = obj.data.copy()
    if not mesh.vertices:
        bpy.data.meshes.remove(mesh)
        raise ValueError(f"{obj.name} has no geometry to paint.")
    positions = numpy.empty(len(mesh.vertices) * 3, dtype=numpy.float64)
    mesh.vertices.foreach_get("co", positions)
    corners = positions.reshape(-1, 3)
    centre = Vector((corners.min(axis=0) + corners.max(axis=0)) / 2)
    mesh.transform(Matrix.Translation(-centre))
    mesh.materials.clear()
    copy = bpy.data.objects.new(f"{obj.name} texture export", mesh)
    scene.collection.objects.link(copy)
    return copy, centre


def mesh_fingerprint(mesh: bpy.types.Mesh) -> str:
    # Tells whether the mesh was edited between the export and the swap.
    positions = numpy.empty(len(mesh.vertices) * 3, dtype=numpy.float32)
    mesh.vertices.foreach_get("co", positions)
    digest = hashlib.sha1(positions.tobytes())
    digest.update(f"{len(mesh.polygons)}|{len(mesh.uv_layers)}".encode())
    return digest.hexdigest()


def discard_copy(copy: bpy.types.Object) -> None:
    mesh = copy.data
    bpy.data.objects.remove(copy)
    if mesh is not None and mesh.users == 0:
        bpy.data.meshes.remove(mesh)


def swap_mesh(obj: bpy.types.Object, mesh: bpy.types.Mesh, centre: Vector) -> None:
    mesh.transform(Matrix.Translation(centre))
    old = obj.data
    name = old.name
    obj.data = mesh
    if old.users == 0:
        bpy.data.meshes.remove(old)
    mesh.name = name


def paint_id(obj: bpy.types.Object) -> str:
    # A stable id for the object's maps and material, so renaming it keeps them.
    value = obj.get(PAINT_ID_KEY)
    if not isinstance(value, str) or not value:
        value = uuid.uuid4().hex
        obj[PAINT_ID_KEY] = value
    return value


def store_maps(
    maps: dict[MapKind, Path], obj: bpy.types.Object, blend_path: str
) -> dict[MapKind, bpy.types.Image]:
    object_name = obj.name
    owner_id = paint_id(obj)
    folder = texture_folder(blend_path, object_name)
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
    images: dict[MapKind, bpy.types.Image] = {}
    for kind, source in maps.items():
        name = map_file_name(object_name, kind)
        path = source
        if folder is not None:
            path = folder / name
            shutil.copyfile(source, path)
        images[kind] = _loaded(_owner(owner_id, kind), name, path, blend_path)
        if kind in _NON_COLOR:
            images[kind].colorspace_settings.name = "Non-Color"
    return images


def build_material(
    obj: bpy.types.Object, images: dict[MapKind, bpy.types.Image]
) -> bpy.types.Material:
    # Found by the object's paint id, never by name, so a user material called M_<object> is
    # left alone and long names that Blender cuts cannot share one material.
    owner = paint_id(obj)
    material = next((item for item in bpy.data.materials if item.get(OWNER_KEY) == owner), None)
    if material is None:
        material = bpy.data.materials.new(material_name(obj.name))
        material[OWNER_KEY] = owner
    nodes, links = material.node_tree.nodes, material.node_tree.links
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    output.location = (400.0, 0.0)
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])
    for row, (kind, image) in enumerate(sorted(images.items())):
        texture = nodes.new("ShaderNodeTexImage")
        texture.image = image
        texture.location = (-500.0, 300.0 - row * 300.0)
        if kind is MapKind.AO:
            # Engines read AO from the glTF occlusion slot; it does not darken Blender's shading.
            group = nodes.new("ShaderNodeGroup")
            group.node_tree = _gltf_output_group()
            group.location = (0.0, -400.0)
            links.new(texture.outputs["Color"], group.inputs[OCCLUSION_SOCKET])
        else:
            links.new(texture.outputs["Color"], bsdf.inputs[_BSDF_INPUTS[kind]])
    obj.data.materials.clear()
    obj.data.materials.append(material)
    return material


def earlier_maps(obj: bpy.types.Object, skip: frozenset[MapKind]) -> dict[MapKind, bpy.types.Image]:
    # Maps an earlier run made for this object, still valid while the mesh keeps its UV.
    owner_id = paint_id(obj)
    found = {kind: _owned_image(_owner(owner_id, kind)) for kind in MapKind if kind not in skip}
    return {kind: image for kind, image in found.items() if image is not None}


def _owner(owner_id: str, kind: MapKind) -> str:
    return f"{owner_id}|{kind}"


def _owned_image(owner: str) -> bpy.types.Image | None:
    # Found by a key, not by name: image names are cut at 63 bytes and can clash.
    return next((image for image in bpy.data.images if image.get(OWNER_KEY) == owner), None)


def _loaded(owner: str, name: str, path: Path, blend_path: str) -> bpy.types.Image:
    image = _owned_image(owner)
    if image is None:
        image = bpy.data.images.load(str(path))
        image.name = name
        image[OWNER_KEY] = owner
    else:
        if image.packed_file is not None:
            image.unpack(method="REMOVE")
        image.filepath = str(path)
        image.reload()
    if not blend_path:
        image.pack()
        return image
    # Relative to the .blend, so the file and its textures folder can move together.
    image.filepath = bpy.path.relpath(str(path), start=str(Path(blend_path).parent))
    return image


def _gltf_output_group() -> bpy.types.NodeTree:
    group = bpy.data.node_groups.get(GLTF_OUTPUT_GROUP)
    if group is None:
        group = bpy.data.node_groups.new(GLTF_OUTPUT_GROUP, "ShaderNodeTree")
    if OCCLUSION_SOCKET not in group.interface.items_tree:
        group.interface.new_socket(OCCLUSION_SOCKET, in_out="INPUT", socket_type="NodeSocketFloat")
    return group
