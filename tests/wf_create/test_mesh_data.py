import math

import bpy
import pytest
from blend_builders import box_geometry
from mathutils import Matrix

from wf_create.core.refine import capped, tore
from wf_create.services.mesh_data import away_share, patch, tunnels

pytestmark = pytest.mark.blender


def mesh_of(vertices, faces) -> bpy.types.Mesh:
    mesh = bpy.data.meshes.new("shape")
    mesh.from_pydata(vertices, [], faces)
    return mesh


def torus(rings: int = 8, sides: int = 6) -> bpy.types.Mesh:
    vertices = [
        (
            (2 + math.cos(2 * math.pi * s / sides)) * math.cos(2 * math.pi * r / rings),
            (2 + math.cos(2 * math.pi * s / sides)) * math.sin(2 * math.pi * r / rings),
            math.sin(2 * math.pi * s / sides),
        )
        for r in range(rings)
        for s in range(sides)
    ]
    faces = [
        (
            r * sides + s,
            ((r + 1) % rings) * sides + s,
            ((r + 1) % rings) * sides + (s + 1) % sides,
            r * sides + (s + 1) % sides,
        )
        for r in range(rings)
        for s in range(sides)
    ]
    return mesh_of(vertices, faces)


def split_box() -> bpy.types.Mesh:
    # Every face with its own corners, as the glTF importer leaves a mesh along its seams.
    vertices, faces = box_geometry((0.0, 0.0, 0.0))
    split = [vertices[index] for face in faces for index in face]
    return mesh_of(split, [tuple(range(4 * n, 4 * n + 4)) for n in range(len(faces))])


def object_of(mesh: bpy.types.Mesh, location=(0.0, 0.0, 0.0)) -> bpy.types.Object:
    obj = bpy.data.objects.new(mesh.name, mesh)
    # Outside a scene nothing evaluates the location into the world matrix.
    obj.matrix_world = Matrix.Translation(location)
    return obj


def box_without_bottom() -> bpy.types.Mesh:
    vertices, faces = box_geometry((0.0, 0.0, 0.0))
    return mesh_of(vertices, [face for face in faces if face != (0, 2, 6, 4)])


def test_tunnels_counts_holes_through_the_surface():
    assert tunnels([split_box()]) == 0
    assert tunnels([torus()]) == 1
    assert tunnels([torus(), torus(), split_box()]) == 2
    assert tunnels([bpy.data.meshes.new("empty")]) == 0


@pytest.mark.parametrize(
    ("before", "after", "torn"),
    [(125, 4000, True), (125, 300, False), (0, 40, False), (0, 600, True), (400, 1300, True)],
)
def test_tore_needs_many_new_tunnels(before, after, torn):
    assert tore(before, after) is torn


def test_away_share_is_nothing_for_the_same_surface():
    base = object_of(mesh_of(*box_geometry((0.0, 0.0, 0.0))))
    same = object_of(mesh_of(*box_geometry((0.0, 0.0, 0.0))))

    share = away_share([same], [base], 0.03)

    assert share == 0.0


def test_away_share_counts_a_face_laid_over_an_opening():
    base = object_of(box_without_bottom())
    closed = object_of(mesh_of(*box_geometry((0.0, 0.0, 0.0))))

    share = away_share([closed], [base], 0.03)

    # The bottom holds 1 of the 10 square units of the closed box's surface.
    assert share == pytest.approx(0.1)


def test_away_share_measures_where_the_objects_are_placed():
    base = object_of(mesh_of(*box_geometry((0.0, 0.0, 0.0))), location=(5.0, 0.0, 0.0))
    moved = object_of(mesh_of(*box_geometry((0.0, 0.0, 0.0))), location=(5.0, 0.0, 0.0))
    elsewhere = object_of(mesh_of(*box_geometry((0.0, 0.0, 0.0))))

    assert away_share([moved], [base], 0.03) == 0.0
    assert away_share([elsewhere], [base], 0.03) == 1.0


def test_patch_takes_off_a_face_laid_over_an_opening():
    base = object_of(box_without_bottom())
    closed = object_of(mesh_of(*box_geometry((0.0, 0.0, 0.0))))

    patch([closed], [base], 0.03)

    assert len(closed.data.polygons) == 5
    assert min(polygon.center.z for polygon in closed.data.polygons) == pytest.approx(0.0)


def test_patch_takes_the_rim_of_a_plate_with_it_and_keeps_detail_apart_from_it():
    # A floor 1 wide; a wall rises from its edge, its first 4 cm within the cut distance of the
    # floor and the rest beyond it; a small tile floats 2 cm above the floor, alone.
    base = object_of(mesh_of([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [(0, 1, 2, 3)]))
    vertices = [
        (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
        (1, 0, 0.04), (1, 1, 0.04), (1, 0, 0.5), (1, 1, 0.5),
        (0.4, 0.4, 0.02), (0.5, 0.4, 0.02), (0.5, 0.5, 0.02), (0.4, 0.5, 0.02),
    ]  # fmt: skip
    faces = [(0, 1, 2, 3), (1, 4, 5, 2), (4, 6, 7, 5), (8, 9, 10, 11)]
    refined = object_of(mesh_of(vertices, faces))

    patch([refined], [base], 0.03)

    heights = sorted(round(polygon.center.z, 3) for polygon in refined.data.polygons)
    assert heights == [0.0, 0.02]


def test_patch_fills_where_the_objects_lost_the_base_surface():
    base = object_of(mesh_of(*box_geometry((0.0, 0.0, 0.0))))
    opened = object_of(box_without_bottom())

    patch([opened], [base], 0.03)

    bottom = [polygon for polygon in opened.data.polygons if polygon.center.z < -0.9]
    assert sum(polygon.area for polygon in bottom) == pytest.approx(1.0)
    assert len(opened.data.polygons) == 5 + len(bottom)


def test_patch_puts_the_filling_where_the_object_is_placed():
    base = object_of(mesh_of(*box_geometry((0.0, 0.0, 0.0))))
    vertices, faces = box_geometry((-5.0, 0.0, 0.0))
    opened = object_of(
        mesh_of(vertices, [face for face in faces if face != (0, 2, 6, 4)]), location=(5.0, 0, 0)
    )

    patch([opened], [base], 0.03)

    bottom = [polygon for polygon in opened.data.polygons if polygon.center.z < -0.9]
    assert bottom
    assert all(polygon.center.x == pytest.approx(-5.0, abs=0.5) for polygon in bottom)


@pytest.mark.parametrize(("share", "covered"), [(0.0, False), (0.01, False), (0.03, True)])
def test_capped_needs_more_than_a_sliver_of_new_surface(share, covered):
    assert capped(share) is covered
