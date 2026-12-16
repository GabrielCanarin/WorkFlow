import math

import bpy
import pytest
from blend_builders import box_geometry

from wf_create.core.refine import tore
from wf_create.services.mesh_data import tunnels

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
