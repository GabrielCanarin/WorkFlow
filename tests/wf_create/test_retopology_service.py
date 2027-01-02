import math

import bmesh
import bpy
import numpy
import pytest
from mathutils import Matrix, Vector

from wf_create.core import contract
from wf_create.core.mirror import Plane
from wf_create.services.heat_paint import read_paint
from wf_create.services.retopology import (
    measure_sides,
    mirror_planes,
    needs_measuring,
    own_results,
    place_parts,
    place_quads,
    read_surface,
)

pytestmark = [pytest.mark.blender, pytest.mark.usefixtures("clean_scene", "registered")]

SQUARE = numpy.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], dtype=float)
QUAD = numpy.array([(0, 1, 2, 3)])


def add_mesh(name: str, matrix: Matrix | None = None) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(2, 0, 0), (6, 0, 0), (6, 4, 0), (2, 4, 0)], [], [(0, 1, 2, 3)])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    if matrix is not None:
        obj.matrix_world = matrix
    bpy.context.view_layer.update()
    return obj


def read(obj: bpy.types.Object):
    return read_surface(obj, bpy.context.evaluated_depsgraph_get())


def world_points(obj: bpy.types.Object) -> list[Vector]:
    bpy.context.view_layer.update()
    return [obj.matrix_world @ vertex.co for vertex in obj.data.vertices]


def test_read_surface_centres_and_sizes_the_mesh():
    surface = read(add_mesh("Flag"))

    assert surface.points.min(axis=0) == pytest.approx((-0.5, -0.5, 0))
    assert surface.points.max(axis=0) == pytest.approx((0.5, 0.5, 0))
    assert surface.triangles.shape == (2, 3)


def test_read_surface_includes_the_modifiers():
    obj = add_mesh("Flag")
    obj.modifiers.new("array", "ARRAY").count = 3

    assert len(read(obj).triangles) == 6


def test_read_surface_keeps_the_proportions_a_scaled_object_has_in_the_scene():
    surface = read(add_mesh("Flag", Matrix.Diagonal((3, 1, 1, 1))))

    size = numpy.ptp(surface.points, axis=0)
    assert size == pytest.approx((1, 1 / 3, 0))


@pytest.mark.parametrize("scale", [(0, 1, 1), (0, 0, 0)])
def test_read_surface_of_an_object_without_scale_raises(scale):
    obj = add_mesh("Flag", Matrix.Diagonal((*scale, 1)))

    with pytest.raises(ValueError, match="scale of zero"):
        read(obj)


def test_read_surface_without_faces_raises():
    obj = add_mesh("Flag")
    obj.data.clear_geometry()

    with pytest.raises(ValueError, match="Flag has no faces"):
        read(obj)


def test_read_surface_with_every_point_in_one_place_raises():
    obj = add_mesh("Flag")
    obj.data.transform(Matrix.Scale(0, 4))

    with pytest.raises(ValueError, match="Flag has no size"):
        read(obj)


def test_place_quads_puts_the_new_mesh_over_the_original():
    turned = Matrix.LocRotScale(
        Vector((5, -2, 1)), Matrix.Rotation(math.radians(30), 3, "X").to_quaternion(), (2, 1, -1)
    )
    source = add_mesh("Flag", turned)
    surface = read(source)

    result = place_quads(source, surface.points, QUAD, surface.to_local, bpy.context.scene)

    assert [tuple(point) for point in world_points(result)] == [
        pytest.approx(tuple(point), abs=1e-5) for point in world_points(source)
    ]
    assert result.name == "Flag Retopology"
    assert result[contract.STAGE_KEY] == contract.RETOPOLOGY_STAGE
    assert result.wf_create_retopology.source == source
    assert [c.name for c in result.users_collection] == [contract.RETOPOLOGY_COLLECTION_NAME]
    assert result.data.polygons[0].use_smooth
    assert not result.data.uv_layers
    assert not result.data.materials


def test_place_quads_again_replaces_the_previous_mesh():
    source = add_mesh("Flag")
    old = place_quads(source, SQUARE, QUAD, Matrix(), bpy.context.scene)
    old_mesh = old.data.name

    new = place_quads(source, SQUARE * 2, QUAD, Matrix(), bpy.context.scene)

    assert {obj.name for obj in bpy.data.objects} == {"Flag", "Flag Retopology"}
    assert new.name == "Flag Retopology"
    assert len(bpy.data.meshes) == 2
    assert bpy.data.meshes[old_mesh] == new.data
    assert source.wf_create_retopology.result == new


def test_place_quads_keeps_a_copy_the_user_made_of_the_previous_mesh():
    source = add_mesh("Flag")
    old = place_quads(source, SQUARE, QUAD, Matrix(), bpy.context.scene)
    kept = old.copy()
    kept.data = old.data.copy()
    kept.name = "Kept"
    bpy.context.scene.collection.objects.link(kept)

    place_quads(source, SQUARE, QUAD, Matrix(), bpy.context.scene)

    assert {obj.name for obj in bpy.data.objects} == {"Flag", "Flag Retopology", "Kept"}


def test_place_quads_for_a_copy_of_the_original_leaves_the_other_result():
    source = add_mesh("Flag")
    first = place_quads(source, SQUARE, QUAD, Matrix(), bpy.context.scene)
    copy = source.copy()
    copy.name = "Other"
    bpy.context.scene.collection.objects.link(copy)

    second = place_quads(copy, SQUARE, QUAD, Matrix(), bpy.context.scene)

    assert first.name == "Flag Retopology"
    assert second.name == "Other Retopology"
    assert source.wf_create_retopology.result == first


def place_two(source: bpy.types.Object, **more) -> list[bpy.types.Object]:
    points = numpy.array([(x, y, 0) for x in (0, 1, 2) for y in (0, 1)], dtype=float)
    quads = numpy.array([(0, 2, 3, 1), (2, 4, 5, 3)])
    given = Matrix(), bpy.context.scene
    return place_parts(source, points, quads, *given, part=numpy.array([1, 0]), **more)


def test_place_parts_makes_a_mesh_of_each_with_only_its_own_vertices():
    source = add_mesh("Flag", Matrix.Translation((0, 0, 3)))

    made = place_two(source)

    assert [obj.name for obj in made] == ["Flag Part 1", "Flag Part 2"]
    assert [len(obj.data.vertices) for obj in made] == [4, 4]
    assert [min(point.x for point in world_points(obj)) for obj in made] == [1, 0]
    assert all(point.z == 3 for obj in made for point in world_points(obj))
    for obj in made:
        assert obj[contract.STAGE_KEY] == contract.RETOPOLOGY_STAGE
        assert obj.wf_create_retopology.source == source
    assert own_results(source) == made


def test_place_parts_gives_each_part_its_own_paint():
    paint = numpy.arange(12.0).reshape(6, 2) / 12

    first, second = place_two(add_mesh("Flag"), paint=paint)

    assert read_paint(first.data) == pytest.approx(paint[2:])
    assert read_paint(second.data) == pytest.approx(paint[:4])


def test_place_quads_after_parts_takes_all_of_them_away():
    source = add_mesh("Flag")
    place_two(source)

    place_quads(source, SQUARE, QUAD, Matrix(), bpy.context.scene)

    assert {obj.name for obj in bpy.data.objects} == {"Flag", "Flag Retopology"}
    assert len(bpy.data.meshes) == 2


def test_own_results_leave_out_a_part_the_user_deleted():
    source = add_mesh("Flag")
    first, second = place_two(source)
    bpy.data.objects.remove(second)

    assert own_results(source) == [first]


def add_box(size: tuple, matrix: Matrix | None = None) -> bpy.types.Object:
    # From the origin of the object to `size`, so its middle is somewhere else.
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1, matrix=Matrix.Translation((0.5, 0.5, 0.5)))
    mesh = bpy.data.meshes.new("Box")
    bm.to_mesh(mesh)
    bm.free()
    mesh.transform(Matrix.Diagonal((*size, 1)))
    obj = bpy.data.objects.new("Box", mesh)
    bpy.context.scene.collection.objects.link(obj)
    if matrix is not None:
        obj.matrix_world = matrix
    bpy.context.view_layer.update()
    return obj


def test_measure_sides_turns_on_the_axes_that_match_and_finds_their_middle():
    box = add_box((4, 2, 1), Matrix.Rotation(math.radians(30), 4, "Z"))
    settings = box.wf_create_retopology

    measure_sides(box, read(box))

    assert list(settings.mirror) == [True, True, True]
    assert list(settings.mirror_at) == pytest.approx([2, 1, 0.5], abs=1e-3)
    assert list(settings.alike) == pytest.approx([1, 1, 1], abs=0.01)
    assert not needs_measuring(box)


def test_measure_sides_of_a_changed_mesh_keeps_what_the_user_chose():
    box = add_box((4, 2, 1))
    settings = box.wf_create_retopology
    measure_sides(box, read(box))
    settings.mirror = (False, True, False)
    bm = bmesh.new()
    bm.from_mesh(box.data)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.to_mesh(box.data)
    bm.free()
    box.data.transform(Matrix.Translation((1, 0, 0)))
    bpy.context.view_layer.update()

    assert needs_measuring(box)
    measure_sides(box, read(box))

    assert list(settings.mirror) == [False, True, False]
    assert settings.mirror_at[0] == pytest.approx(3, abs=1e-3)


@pytest.mark.parametrize(
    ("scale", "below", "side"),
    [((1, 1, 1), False, 1), ((1, 1, 1), True, -1), ((-1, 1, 1), False, -1)],
)
def test_mirror_planes_keep_the_side_of_the_object_the_user_chose(scale, below, side):
    box = add_box((4, 2, 1), Matrix.Diagonal((*scale, 1)))
    settings = box.wf_create_retopology
    settings.mirror = (True, False, False)
    settings.mirror_at = (2, 0, 0)
    settings.mirror_below = (below, False, False)

    (plane,) = mirror_planes(box, read(box).to_local)

    assert plane == Plane(0, pytest.approx(0, abs=1e-6), side)


@pytest.mark.parametrize("scale", [(1, 1, 1), (-2, 1, 3)])
def test_measure_sides_follows_a_moved_origin_and_applied_transforms(scale):
    # Both leave the mesh with the same faces, somewhere else around its origin.
    box = add_box((4, 2, 1), Matrix.LocRotScale((1, 2, 3), None, scale))
    settings = box.wf_create_retopology
    measure_sides(box, read(box))
    middle = box.matrix_world @ Vector(settings.mirror_at)

    box.data.transform(box.matrix_world)
    box.matrix_world = Matrix()
    bpy.context.view_layer.update()

    assert needs_measuring(box)
    measure_sides(box, read(box))
    assert not needs_measuring(box)
    assert tuple(settings.mirror_at) == pytest.approx(tuple(middle), abs=1e-3)
    assert list(settings.mirror) == [True, True, True]


def add_wedge() -> bpy.types.Object:
    # Symmetric across Y alone.
    wedge = add_box((4, 2, 1))
    for vertex in wedge.data.vertices:
        if vertex.co.x > 2 and vertex.co.z > 0.5:
            vertex.co.z = 0.1
    bpy.context.view_layer.update()
    return wedge


def test_measure_sides_turns_the_mirror_with_a_rotation_that_was_applied():
    wedge = add_wedge()
    settings = wedge.wf_create_retopology
    measure_sides(wedge, read(wedge))
    assert list(settings.mirror) == [False, True, False]

    wedge.data.transform(Matrix.Rotation(math.radians(90), 4, "Z"))
    bpy.context.view_layer.update()
    measure_sides(wedge, read(wedge))

    assert list(settings.mirror) == [True, False, False]


def test_measure_sides_after_moving_the_origin_keeps_what_the_user_chose():
    wedge = add_wedge()
    settings = wedge.wf_create_retopology
    measure_sides(wedge, read(wedge))
    settings.mirror = (True, False, False)
    settings.mirror_below = (True, False, False)

    wedge.data.transform(Matrix.Translation((-2, 5, 1)))
    bpy.context.view_layer.update()
    measure_sides(wedge, read(wedge))

    assert list(settings.mirror) == [True, False, False]
    assert list(settings.mirror_below) == [True, False, False]
    assert settings.mirror_at[1] == pytest.approx(6, abs=1e-3)


def test_the_front_of_a_model_is_the_side_kept_at_first():
    # In Blender a model looks towards -Y.
    box = add_box((4, 2, 1))
    assert list(box.wf_create_retopology.mirror_below) == [False, True, False]

    measure_sides(box, read(box))

    assert list(box.wf_create_retopology.mirror_below) == [False, True, False]


def test_needs_measuring_stays_quiet_when_only_the_object_moves():
    box = add_box((4, 2, 1))
    measure_sides(box, read(box))

    box.matrix_world = Matrix.LocRotScale((1, 2, 3), None, (2, 2, 2))

    assert not needs_measuring(box)
