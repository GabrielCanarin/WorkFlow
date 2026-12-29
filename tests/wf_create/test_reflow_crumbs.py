import numpy
import pytest
from surface_shapes import cube, flat, ring

from wf_create.reflow.crumbs import crumbs_of
from wf_create.reflow.faults import faults
from wf_create.reflow.pieces import Pieces
from wf_create.reflow.quad_mesh import torn_edges
from wf_create.services.surface_topology import Surface, face_normals

# A quad of these shapes is about one unit long.
SIDE = 20


def beside_a_sheet(surface: Surface, size=(1, 1, 1), turn: float = 0.0) -> Pieces:
    # The shape so large, far above a large sheet.
    sheet, faces = flat(SIDE, SIDE)
    points = surface.points / numpy.maximum(numpy.ptp(surface.points, axis=0), 1e-9) * size
    points = points @ numpy.linalg.qr(numpy.eye(3) + turn * numpy.ones((3, 3)))[0]
    points = numpy.concatenate((sheet, numpy.add(points, (5, 5, 9))))
    triangles = numpy.concatenate((faces, surface.triangles + len(sheet)))
    return Pieces(points, triangles, SIDE**2, None)


def volume(points: numpy.ndarray, triangles: numpy.ndarray) -> float:
    a, b, c = (points - points.mean(axis=0))[triangles].transpose(1, 0, 2)
    return float((numpy.cross(a, b) * c).sum() / 6)


def halved(quads: numpy.ndarray) -> numpy.ndarray:
    return numpy.concatenate((quads[:, :3], quads[:, [0, 2, 3]]))


@pytest.mark.parametrize("turn", [0.0, 0.7])
def test_a_crumb_becomes_a_box_that_lies_on_it(turn):
    pieces = beside_a_sheet(cube(4), turn=turn)

    numbers, mesh = crumbs_of(pieces)

    assert len(numbers) == 1
    assert pieces.areas[numbers[0]] == pytest.approx(6)
    assert len(mesh.quads) == 6
    assert not torn_edges(mesh)
    assert volume(mesh.points, halved(mesh.quads)) == pytest.approx(1, rel=0.01)


def test_a_long_crumb_gets_more_quads_along():
    mesh = crumbs_of(beside_a_sheet(cube(8), (2.8, 0.5, 0.3)))[1]

    assert len(mesh.quads) == 3 * 4 + 2


def test_a_round_crumb_has_nothing_wrong():
    round_one = cube(8)
    middle = round_one.points.mean(axis=0)
    away = round_one.points - middle
    ball = Surface.of(away / numpy.linalg.norm(away, axis=1)[:, None], round_one.triangles)

    mesh = crumbs_of(beside_a_sheet(ball, (2, 2, 2)))[1]

    assert len(mesh.quads)
    assert not faults(mesh).any()


def test_a_crumb_of_a_sheet_becomes_a_grid():
    sheet, faces = flat(4, 4)

    mesh = crumbs_of(beside_a_sheet(Surface.of(sheet, faces), (2, 1, 1)))[1]

    assert len(mesh.quads) == 2
    assert face_normals(mesh.points, halved(mesh.quads))[0][:, 2] == pytest.approx(1)


def test_a_crumb_looks_the_way_it_did():
    shape = cube(4)
    turned_in = Surface.of(shape.points, shape.triangles[:, ::-1])

    mesh = crumbs_of(beside_a_sheet(turned_in))[1]

    assert volume(mesh.points, halved(mesh.quads)) < 0


@pytest.mark.parametrize(("shape", "size"), [(cube(8), (4, 1, 1)), (ring(24, 12), (2.9, 2.9, 0.4))])
def test_a_crumb_is_neither_large_nor_far_from_its_quads(shape, size):
    numbers, mesh = crumbs_of(beside_a_sheet(shape, size))

    assert not len(numbers)
    assert not len(mesh.quads)
