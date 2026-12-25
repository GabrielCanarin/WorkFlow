import numpy
import pytest

from wf_create.services.surface_quadrics import Quadrics
from wf_create.services.surface_reweave import Cloth
from wf_create.services.surface_topology import quad_edges, triangle_tree

pytestmark = pytest.mark.blender

SIDE = 8


def sheet(height=0.0):
    # Unit quads, with the middle vertex this high.
    x, y = numpy.meshgrid(numpy.arange(SIDE + 1.0), numpy.arange(SIDE + 1.0), indexing="ij")
    points = numpy.stack((x, y, numpy.zeros_like(x)), axis=2).reshape(-1, 3)
    points[len(points) // 2, 2] = height
    corner = (numpy.arange(SIDE)[:, None] * (SIDE + 1) + numpy.arange(SIDE)).reshape(-1)
    beside = corner + SIDE + 1
    return points, numpy.stack((corner, beside, beside + 1, corner + 1), axis=1)


def with_turned_edge(quads, place):
    # The edge between a quad and the one after it joins the next two corners around both.
    quads = quads.copy()
    a, b, c, d = quads[place]
    _, _, e, f = quads[place + 1]
    assert (d, c) == tuple(quads[place + 1, :2])
    quads[place], quads[place + 1] = (a, b, c, e), (a, e, f, d)
    return quads


def cloth_of(points, quads):
    tree = triangle_tree(points, numpy.concatenate((quads[:, :3], quads[:, [0, 2, 3]])))

    def on_surface(places):
        hits = [tree.find_nearest(place)[:2] for place in places.tolist()]
        return tuple(numpy.array(hits).reshape(-1, 2, 3).transpose(1, 0, 2))

    return Cloth(points, quads, Quadrics.of(points, quads, numpy.ones(len(points))), on_surface)


def valences(cloth):
    edges = quad_edges(numpy.array(list(cloth.quads.values())))
    places = numpy.array(cloth.points)
    inner = ((places[:, :2] > 0) & (places[:, :2] < SIDE)).all(axis=1)
    count = numpy.bincount(edges.ravel(), minlength=len(places))
    return count[inner & (count > 0)]


def test_reweave_takes_out_irregular_vertices_a_flat_sheet_does_not_need():
    points, quads = sheet()
    cloth = cloth_of(points, with_turned_edge(quads, 3 * SIDE + 3))
    assert (valences(cloth) != 4).sum() == 4

    cloth.reweave()

    assert (valences(cloth) == 4).all()
    assert numpy.abs(numpy.array(cloth.points)[:, 2]).max() < 1e-6
    assert len(cloth.quadrics.areas) == len(cloth.points)


def test_reweave_leaves_a_regular_sheet_alone():
    points, quads = sheet()
    cloth = cloth_of(points, quads)

    cloth.reweave()

    assert list(cloth.quads.values()) == [tuple(quad) for quad in quads.tolist()]


def test_reweave_does_not_cut_off_a_point():
    points, quads = sheet(height=3.0)
    cloth = cloth_of(points, with_turned_edge(quads, 3 * SIDE + 2))

    cloth.reweave()

    used = numpy.unique(list(cloth.quads.values()))
    assert numpy.array(cloth.points)[used, 2].max() > 2.5


def test_reweave_gives_up_where_three_quads_share_an_edge():
    # As a torn mesh has them: there is no single outline around such a place.
    points, quads = sheet()
    foot = [10, 11]
    points = numpy.concatenate((points, points[foot] + (0, 0, 1)))
    wall = [[*foot, len(points) - 1, len(points) - 2]]
    quads = numpy.concatenate((with_turned_edge(quads, 3 * SIDE + 3), wall))
    cloth = cloth_of(points, quads)

    cloth.reweave()

    assert tuple(wall[0]) in cloth.quads.values()
