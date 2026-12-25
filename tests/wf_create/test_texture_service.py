from pathlib import Path

import bpy
import numpy
import pytest
from blend_builders import save_image
from mathutils import Vector

from wf_create.core.texture_graph import MapKind
from wf_create.services.importer import discard_imported
from wf_create.services.texture import (
    GLTF_OUTPUT_GROUP,
    build_material,
    earlier_maps,
    export_copy,
    store_maps,
    swap_mesh,
)

pytestmark = pytest.mark.blender


@pytest.fixture
def scene(registered):
    bpy.ops.wm.read_homefile(use_empty=True)
    return bpy.context.scene


def box(scene, name: str, low: tuple, high: tuple) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    corners = [
        (x, y, z) for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])
    ]
    mesh.from_pydata(corners, [], [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1)])
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    return obj


def positions(mesh: bpy.types.Mesh) -> numpy.ndarray:
    values = numpy.empty(len(mesh.vertices) * 3, dtype=numpy.float64)
    mesh.vertices.foreach_get("co", values)
    return values.reshape(-1, 3)


@pytest.fixture
def maps(tmp_path) -> dict[MapKind, Path]:
    folder = tmp_path / "engine"
    folder.mkdir()
    return {kind: save_image(folder / f"{kind.value}.png", 8, 8) for kind in MapKind}


def test_export_copy_centres_the_mesh_without_materials(scene):
    obj = box(scene, "Car", (1.0, 2.0, 0.0), (3.0, 6.0, 2.0))
    obj.data.materials.append(bpy.data.materials.new("Paint"))

    exported = export_copy(obj, scene)
    copy, centre = exported.obj, exported.centre

    corners = positions(copy.data)
    assert tuple(centre) == pytest.approx((2.0, 4.0, 1.0))
    assert corners.min(axis=0) == pytest.approx([-1.0, -2.0, -1.0])
    assert len(copy.data.materials) == 0
    assert len(obj.data.materials) == 1
    discard_imported([copy])
    assert len(bpy.data.objects) == 1


def test_swap_mesh_keeps_the_object_and_its_place(scene):
    obj = box(scene, "Car", (1.0, 2.0, 0.0), (3.0, 6.0, 2.0))
    obj.location = (5.0, 0.0, 0.0)
    obj["wf_stage"] = "create"
    old_name = obj.data.name
    unwrapped = box(scene, "scratch", (-1.0, -2.0, -1.0), (1.0, 2.0, 1.0))
    new_mesh = unwrapped.data
    bpy.data.objects.remove(unwrapped)

    swap_mesh(obj, new_mesh, Vector((2.0, 4.0, 1.0)))

    assert obj.data == new_mesh
    assert obj.data.name == old_name
    assert obj["wf_stage"] == "create"
    assert tuple(obj.location) == pytest.approx((5.0, 0.0, 0.0))
    assert positions(obj.data).min(axis=0) == pytest.approx([1.0, 2.0, 0.0])
    assert len(bpy.data.meshes) == 1


def test_store_maps_packs_images_when_the_blend_was_never_saved(scene, maps):
    images = store_maps(maps, box(scene, "Car.001", (0, 0, 0), (1, 1, 1)), "")

    assert set(images) == set(MapKind)
    assert all(image.packed_file is not None for image in images.values())
    assert images[MapKind.COLOR].name == "T_Car_001_9b6f08_BaseColor.png"
    assert images[MapKind.COLOR].colorspace_settings.name == "sRGB"
    assert images[MapKind.ROUGHNESS].colorspace_settings.name == "Non-Color"


def test_store_maps_writes_beside_a_saved_blend_and_reloads_on_a_second_run(scene, maps, tmp_path):
    blend = tmp_path / "project" / "scene.blend"

    car = box(scene, "Car", (0, 0, 0), (1, 1, 1))
    store_maps(maps, car, str(blend))
    images = store_maps(maps, car, str(blend))

    folder = tmp_path / "project" / "textures" / "Car"
    assert sorted(path.name for path in folder.iterdir()) == [
        "T_Car_AO.png",
        "T_Car_BaseColor.png",
        "T_Car_Metallic.png",
        "T_Car_Normal.png",
        "T_Car_Roughness.png",
    ]
    assert images[MapKind.METAL].filepath == "//textures/Car/T_Car_Metallic.png"
    assert images[MapKind.METAL].packed_file is None
    assert len(bpy.data.images) == 5


def test_build_material_links_only_the_given_maps(scene, maps):
    obj = box(scene, "Car", (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    images = store_maps({MapKind.COLOR: maps[MapKind.COLOR]}, obj, "")

    material = build_material(obj, images)

    bsdf = material.node_tree.nodes["Principled BSDF"]
    assert list(obj.data.materials) == [material]
    assert material.name == "M_Car"
    assert bsdf.inputs["Base Color"].is_linked
    assert not bsdf.inputs["Metallic"].is_linked
    assert not bsdf.inputs["Roughness"].is_linked


def test_build_material_sends_ao_to_the_gltf_occlusion_not_the_shading(scene, maps):
    obj = box(scene, "Car", (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    images = store_maps(maps, obj, "")

    material = build_material(obj, images)
    build_material(obj, images)

    nodes = material.node_tree.nodes
    group = next(node for node in nodes if node.bl_idname == "ShaderNodeGroup")
    assert group.node_tree.name == GLTF_OUTPUT_GROUP
    assert group.inputs["Occlusion"].links[0].from_node.image == images[MapKind.AO]
    assert len([node for node in nodes if node.bl_idname == "ShaderNodeTexImage"]) == 5
    assert len(bpy.data.materials) == 1


def test_build_material_bends_the_light_with_the_normal_map(scene, maps):
    obj = box(scene, "Car", (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    images = store_maps(maps, obj, "")

    material = build_material(obj, images)

    bend = material.node_tree.nodes["Principled BSDF"].inputs["Normal"].links[0].from_node
    assert bend.bl_idname == "ShaderNodeNormalMap"
    assert bend.inputs["Color"].links[0].from_node.image == images[MapKind.NORMAL]
    assert images[MapKind.NORMAL].colorspace_settings.name == "Non-Color"


def test_export_copy_takes_the_mesh_before_its_modifiers(scene):
    obj = box(scene, "Car", (0.0, 0.0, 0.0), (2.0, 2.0, 2.0))
    obj.modifiers.new("Smooth", "SUBSURF")

    copy = export_copy(obj, scene).obj

    assert len(copy.data.vertices) == len(obj.data.vertices)
    discard_imported([copy])


def test_earlier_maps_are_found_for_a_long_object_name(scene, maps):
    obj = box(
        scene, "A very long object name that goes past the image name limit", (0,) * 3, (1,) * 3
    )
    other = box(scene, "Other", (0, 0, 0), (1, 1, 1))

    store_maps(maps, obj, "")

    assert set(earlier_maps(obj, frozenset())) == set(MapKind)
    assert not earlier_maps(other, frozenset())


def test_earlier_maps_and_material_follow_a_renamed_object(scene, maps):
    obj = box(scene, "Chair", (0, 0, 0), (1, 1, 1))
    material = build_material(obj, store_maps(maps, obj, ""))
    obj.name = "Sofa"

    assert set(earlier_maps(obj, frozenset())) == set(MapKind)
    assert build_material(obj, {}) == material


def test_build_material_leaves_a_user_material_with_the_same_name_alone(scene, maps):
    user = bpy.data.materials.new("M_Car")
    user.diffuse_color = (1.0, 0.0, 0.0, 1.0)
    obj = box(scene, "Car", (0, 0, 0), (1, 1, 1))

    material = build_material(obj, store_maps(maps, obj, ""))

    assert material != user
    assert user.diffuse_color[0] == pytest.approx(1.0)
