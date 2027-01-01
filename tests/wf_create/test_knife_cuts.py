from itertools import pairwise

import numpy
import pytest
import surface_shapes as shapes

from wf_create.services.knife import Stroke, View, cuts_of
from wf_create.services.surface_topology import Surface

pytestmark = pytest.mark.blender

# From the front, with z up: two units of the scene are 1000 pixels, and the middle is at 500, 500.
FRONT = View(
    numpy.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 0.1, 0, 0], [0, 0, 0, 1.0]]), (1000, 1000)
)


def seen_from_the_front(surface: Surface, places: list[tuple[float, float]]) -> numpy.ndarray:
    # Where the stroke passes over the mesh, every few pixels.
    corners = numpy.array(places)
    steps = [
        start + share * (end - start)
        for start, end in pairwise(corners)
        for share in numpy.linspace(0, 1, 60)
    ]
    found = []
    for across, up in steps:
        start = (across / 500 - 1, -5.0, up / 500 - 1)
        hit = surface.tree().ray_cast(start, (0, 1, 0))[0]
        if hit is not None:
            found.append(hit[:])
    return numpy.array(found).reshape(-1, 3)


def cut(surface: Surface, places: list[tuple[float, float]], *, closed: bool = False, view=FRONT):
    ring = [*places, places[0]] if closed else places
    stroke = Stroke(places, closed, seen_from_the_front(surface, ring), 0.02)
    return cuts_of(surface.points, surface.triangles, view, stroke)


def post(at: float = 0.0, radius: float = 0.2) -> Surface:
    surface = shapes.cylinder(height=1.6)
    return surface.moved(surface.points * (radius, radius, 1) + (at, 0, -0.8))


def both(first: Surface, second: Surface) -> Surface:
    return Surface.of(
        numpy.concatenate((first.points, second.points)),
        numpy.concatenate((first.triangles, second.triangles + len(first.points))),
    )


def test_a_stroke_across_goes_right_through():
    (ring,) = cut(post(), [(200, 500), (800, 500)])

    assert ring.closed
    assert ring.points[:, 2] == pytest.approx(0, abs=1e-6)
    assert ring.length == pytest.approx(2 * numpy.pi * 0.2, rel=0.01)


def test_a_slanted_stroke_makes_a_slanted_cut():
    (ring,) = cut(post(), [(200, 350), (800, 650)])

    assert ring.points[:, 2] == pytest.approx(ring.points[:, 0] / 2, abs=1e-6)


def test_a_stroke_that_stops_inside_goes_on_to_both_edges():
    (ring,) = cut(post(), [(450, 500), (560, 500)])

    assert ring.length == pytest.approx(2 * numpy.pi * 0.2, rel=0.01)


def test_only_what_the_stroke_passes_over_is_cut():
    posts = both(post(-0.5), post(0.5))

    (ring,) = cut(posts, [(100, 500), (450, 500)])

    assert ring.points[:, 0].max() < 0
    assert len(cut(posts, [(100, 500), (900, 500)])) == 2


def test_what_is_hidden_behind_is_not_cut():
    hidden = post(radius=0.1)
    both_posts = both(post(), hidden.moved(numpy.add(hidden.points, (0, 0.6, 0))))

    (ring,) = cut(both_posts, [(200, 500), (800, 500)])

    assert ring.points[:, 1].max() < 0.25


def test_a_closed_stroke_cuts_only_the_side_that_is_seen():
    block = shapes.cube()
    size = float(numpy.ptp(block.points, axis=0).max())
    block = block.moved(block.points / size)

    (ring,) = cut(block, [(400, 400), (600, 400), (600, 600), (400, 600)], closed=True)

    assert ring.closed
    assert ring.length == pytest.approx(4 * 0.4, rel=0.01)
    assert numpy.ptp(ring.points[:, 1]) == pytest.approx(0, abs=1e-6)


def test_a_small_ring_on_a_large_triangle_is_cut():
    points = numpy.array([[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1.0]])
    sheet = Surface.of(points, numpy.array([[0, 1, 2], [0, 2, 3]]))

    (ring,) = cut(sheet, [(600, 420), (680, 420), (680, 500), (600, 500)], closed=True)

    assert ring.closed
    assert ring.length == pytest.approx(4 * 0.16, rel=0.05)


def test_a_cut_of_an_open_sheet_goes_from_edge_to_edge():
    points, triangles = shapes.flat(20, 20)
    points = points - points.mean(axis=0)
    points = points / numpy.ptp(points, axis=0).max()
    sheet = Surface.of(points[:, [0, 2, 1]], triangles)

    (line,) = cut(sheet, [(100, 480), (900, 520)])

    assert not line.closed
    assert line.length == pytest.approx(1, rel=0.02)


def test_a_cut_seen_close_by_is_straight_from_the_eye():
    # An eye two units in front of the middle.
    close = View(
        numpy.array([[2, 0, 0, 0], [0, 0, 2, 0], [0, 0, 0, 0], [0, 1, 0, 2.0]]), (1000, 1000)
    )
    surface = post()
    seen = surface.points[(abs(surface.points[:, 2] - 0.3) < 0.05) & (surface.points[:, 1] < 0)]

    (ring,) = cuts_of(
        surface.points, surface.triangles, close, Stroke([(200, 650), (800, 650)], False, seen, 0.1)
    )

    assert ring.points[:, 2] == pytest.approx(0.15 * (ring.points[:, 1] + 2), abs=1e-6)


def test_nothing_is_cut_beside_the_mesh():
    assert cut(post(), [(800, 500), (900, 500)]) == []
