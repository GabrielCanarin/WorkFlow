import numpy
import pytest
from quad_doubles import needs_engine
from reflow_rings import QUAD, rows, sheet

from wf_create.reflow.quad_mesh import QuadMesh
from wf_create.reflow.rings.fields import field_of
from wf_create.reflow.rings.measures import shapes_of
from wf_create.reflow.rings.squares import Loose, Pull, Squares, flat_field, ways_of

pytestmark = [pytest.mark.blender, needs_engine]

UP = numpy.array([0, 0, 1.0])


def shaken(mesh: QuadMesh, free: numpy.ndarray) -> QuadMesh:
    off = numpy.random.default_rng(3).uniform(-0.3, 0.3, (len(mesh.points), 2)) * QUAD
    points = mesh.points.copy()
    points[free, :2] += off[free]
    return QuadMesh(points, mesh.quads)


def inner_points(mesh: QuadMesh) -> numpy.ndarray:
    return numpy.bincount(mesh.quads.ravel()) == 4


def slant(mesh: QuadMesh) -> float:
    return shapes_of(mesh, numpy.tile(UP, (len(mesh.quads), 1))).slants.mean()


def test_evened_makes_shaken_quads_square_again():
    shape, mesh = sheet(numpy.zeros_like)
    free = inner_points(mesh)
    crooked = shaken(mesh, free)

    points = Squares(mesh.quads, Loose(free, None, None), QUAD).evened(
        crooked.points, shape.nearest, 60
    )

    assert slant(QuadMesh(points, mesh.quads)) < slant(crooked) / 10
    assert (points[~free] == mesh.points[~free]).all()


def test_evened_keeps_the_points_in_the_middle_on_the_plane():
    shape, mesh = sheet(numpy.zeros_like)
    free = inner_points(mesh)
    middle = mesh.points[:, 0] == 20 * QUAD
    crooked = shaken(mesh, free)

    points = Squares(mesh.quads, Loose(free, middle, 20 * QUAD), QUAD).evened(
        crooked.points, shape.nearest, 5
    )

    assert (points[middle & free, 0] == 20 * QUAD).all()


def test_evened_draws_a_row_to_its_line():
    shape, mesh = sheet(numpy.zeros_like)
    free = inner_points(mesh)
    middle = mesh.points.mean(axis=0)
    away = numpy.abs(mesh.points - middle).max(axis=1)
    row = numpy.flatnonzero(away == 3 * QUAD)
    turn = numpy.linspace(0, 2 * numpy.pi, 64, endpoint=False)
    line = middle + 3 * QUAD * numpy.stack((numpy.cos(turn), numpy.sin(turn), 0 * turn), axis=1)
    pull = Pull(row, line, ways_of(line), 5.0, numpy.ones(len(line)))

    points = Squares(mesh.quads, Loose(free, None, None), QUAD).evened(
        mesh.points, shape.nearest, 60, [pull]
    )

    off = numpy.abs(numpy.linalg.norm(points[row] - middle, axis=1) - 3 * QUAD)
    before = numpy.abs(numpy.linalg.norm(mesh.points[row] - middle, axis=1) - 3 * QUAD)
    assert off.max() < before.max() / 4


def test_flat_field_puts_each_new_point_amid_the_ones_beside_it():
    mesh = rows(4)
    outside = [0, 1, 2, 3, 4, 9, 14, 19, 24, 23, 22, 21, 20, 15, 10, 5]
    field = field_of(outside, 1, across=4, shift=0, first=len(mesh.points))

    places, quads = flat_field(field, mesh.points[:, :2])

    grid = places[quads]
    assert places[len(outside) :].mean(axis=0) == pytest.approx([2 * QUAD, 2 * QUAD])
    # None is turned over: all go round the same way.
    turns = numpy.cross(
        numpy.pad(grid[:, 2] - grid[:, 0], ((0, 0), (0, 1))),
        numpy.pad(grid[:, 3] - grid[:, 1], ((0, 0), (0, 1))),
    )[:, 2]
    assert (numpy.sign(turns) == numpy.sign(turns[0])).all()
