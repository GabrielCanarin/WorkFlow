import math

import bpy
import numpy
import pytest

from wf_create.services.hard_edges import HardEdges, mark_hard_edges

pytestmark = [pytest.mark.blender, pytest.mark.usefixtures("clean_scene")]


@pytest.fixture
def roof() -> bpy.types.Mesh:
    # Two faces that turn by 60 degrees where they meet, and an open border.
    mesh = bpy.data.meshes.new("Roof")
    low = -math.tan(math.radians(30))
    places = [(-1, 0, low), (0, 0, 0), (0, 1, 0), (-1, 1, low), (1, 1, low), (1, 0, low)]
    mesh.from_pydata(places, [], [(0, 1, 2, 3), (1, 5, 4, 2)])
    return mesh


def ridge(mesh: bpy.types.Mesh) -> bpy.types.MeshEdge:
    return next(edge for edge in mesh.edges if set(edge.vertices) == {1, 2})


def creases(mesh: bpy.types.Mesh) -> numpy.ndarray:
    found = mesh.attributes.get("crease_edge")
    return numpy.zeros(len(mesh.edges)) if found is None else [entry.value for entry in found.data]


def test_mark_hard_edges_marks_only_what_turns_more_than_the_angle(roof):
    mark_hard_edges(roof, HardEdges(math.radians(50), sharp=True, crease=True))

    assert [edge.use_edge_sharp for edge in roof.edges].count(True) == 1
    assert ridge(roof).use_edge_sharp
    assert sum(creases(roof)) == 1
    assert creases(roof)[ridge(roof).index] == 1


def test_mark_hard_edges_leaves_a_softer_turn(roof):
    mark_hard_edges(roof, HardEdges(math.radians(70), sharp=True, crease=True))

    assert not any(edge.use_edge_sharp for edge in roof.edges)
    assert not any(creases(roof))


@pytest.mark.parametrize(("sharp", "crease"), [(True, False), (False, True), (False, False)])
def test_mark_hard_edges_marks_only_what_is_asked_for(roof, sharp, crease):
    mark_hard_edges(roof, HardEdges(math.radians(50), sharp=sharp, crease=crease))

    assert ridge(roof).use_edge_sharp is sharp
    assert any(creases(roof)) is crease
