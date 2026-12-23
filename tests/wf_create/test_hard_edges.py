import math

import bpy
import numpy
import pytest

from wf_create.services.hard_edges import mark_hard_edges

pytestmark = [pytest.mark.blender, pytest.mark.usefixtures("clean_scene")]


def grid(heights: numpy.ndarray) -> bpy.types.Mesh:
    rows, columns = heights.shape
    places = [(x, y, heights[y, x]) for y in range(rows) for x in range(columns)]
    corners = [y * columns + x for y in range(rows - 1) for x in range(columns - 1)]
    mesh = bpy.data.meshes.new("Grid")
    mesh.from_pydata(places, [], [(at, at + 1, at + columns + 1, at + columns) for at in corners])
    return mesh


def ridge(turns: list[float]) -> bpy.types.Mesh:
    # Two rows of faces that turn by so many degrees along the line where they meet.
    low = -numpy.tan(numpy.radians(turns) / 2)
    return grid(numpy.stack((low, numpy.zeros(len(turns)), low), axis=1))


def sharp(mesh: bpy.types.Mesh) -> set[tuple[int, ...]]:
    return {tuple(sorted(edge.vertices)) for edge in mesh.edges if edge.use_edge_sharp}


def along_the_ridge(mesh: bpy.types.Mesh) -> set[tuple[int, int]]:
    return {(at, at + 3) for at in range(1, len(mesh.vertices) - 3, 3)}


def test_mark_hard_edges_marks_for_the_shading_and_the_subdivision():
    mesh = ridge([60, 60])

    mark_hard_edges(mesh, math.radians(50))

    assert sharp(mesh) == {(1, 4)}
    creased = [entry.value for entry in mesh.attributes["crease_edge"].data]
    assert creased == [float(edge.use_edge_sharp) for edge in mesh.edges]


def test_mark_hard_edges_leaves_a_softer_turn():
    mesh = ridge([60, 60])

    mark_hard_edges(mesh, math.radians(70))

    assert not sharp(mesh)


def test_mark_hard_edges_does_not_break_a_line_where_it_softens():
    mesh = ridge([60, 60, 60, 60, 35, 35, 35, 60, 60, 60])

    mark_hard_edges(mesh, math.radians(50))

    assert sharp(mesh) == along_the_ridge(mesh)


def test_mark_hard_edges_leaves_a_fold_that_is_hard_only_at_one_spot():
    mesh = ridge([60, 60, *[35] * 12])

    mark_hard_edges(mesh, math.radians(50))

    assert not sharp(mesh)


def test_mark_hard_edges_leaves_a_dent_alone():
    heights = numpy.zeros((9, 9))
    heights[4, 4] = 0.6
    mesh = grid(heights)

    mark_hard_edges(mesh, math.radians(28))

    assert not sharp(mesh)


def test_mark_hard_edges_marks_every_side_of_a_box():
    mesh = bpy.data.meshes.new("Box")
    places = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    mesh.from_pydata(places, [], faces)

    mark_hard_edges(mesh, math.radians(40))

    assert len(sharp(mesh)) == 12
