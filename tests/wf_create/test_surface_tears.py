import numpy
import pytest
from surface_shapes import block_with_hole, flat, ring, tunnels

from wf_create.services.surface_tears import _cut, close_openings, close_tears
from wf_create.services.surface_topology import Surface

pytestmark = pytest.mark.blender


def test_close_tears_closes_a_small_hole_and_keeps_the_shape():
    block = block_with_hole(2)
    assert tunnels(block.points, block.triangles) == 1

    points, triangles = close_tears(block.points, block.triangles, 10.0, 0.5)

    closed = Surface.of(points, triangles)
    assert tunnels(points, triangles) == 0
    assert not len(closed.edges.border)
    assert points.min(axis=0) == pytest.approx((0, 0, 0))
    assert points.max(axis=0) == pytest.approx((12, 12, 1))


def test_close_tears_leaves_a_hole_larger_than_the_limit():
    block = block_with_hole(6)

    points, triangles = close_tears(block.points, block.triangles, 10.0, 0.5)

    assert tunnels(points, triangles) == 1
    assert len(triangles) == len(block.triangles)


def test_close_tears_does_not_break_a_thin_handle():
    # The loop across the ring is shorter than the limit, but there is material inside it.
    handle = ring()

    points, triangles = close_tears(handle.points, handle.triangles, 3.0, 0.1)

    assert tunnels(points, triangles) == 1
    assert len(triangles) == len(handle.triangles)


def test_close_openings_caps_a_missing_triangle():
    whole = ring(24, 12)

    points, triangles = close_openings(whole.points, whole.triangles[1:], 1.0)

    assert len(triangles) == len(whole.triangles)
    assert not len(Surface.of(points, triangles).edges.border)


def test_close_openings_that_touch_at_a_point_are_each_closed():
    # A mesh is full of these where two tears meet.
    whole = ring(24, 12)
    corner = whole.triangles[0, 0]
    around = numpy.flatnonzero((whole.triangles == corner).any(axis=1))
    first = whole.triangles[around[0]]
    apart = [at for at in around if numpy.isin(whole.triangles[at], first).sum() == 1]

    points, triangles = close_openings(
        whole.points, numpy.delete(whole.triangles, [around[0], apart[0]], axis=0), 1.0
    )

    assert len(triangles) == len(whole.triangles)
    assert not len(Surface.of(points, triangles).edges.border)


def test_close_tears_of_a_surface_with_a_single_side_changes_nothing():
    # A Moebius strip has no outside.
    count = 40
    turn = numpy.arange(count) / count * numpy.pi
    middle = numpy.stack((numpy.cos(2 * turn), numpy.sin(2 * turn), 0 * turn), axis=1)
    across = middle * numpy.cos(turn)[:, None] + numpy.outer(numpy.sin(turn), (0, 0, 1))
    points = numpy.concatenate((middle - 0.3 * across, middle + 0.3 * across))
    triangles = []
    for here in range(count):
        a, b = here, here + count
        c, d = (here + 1, here + 1 + count) if here + 1 < count else (count, 0)
        triangles += [(a, c, d), (a, d, b)]

    _, kept = close_tears(points, numpy.array(triangles), 1.0, 0.1)

    assert len(kept) == len(triangles)


def test_cut_leaves_a_loop_that_runs_along_the_end_of_the_surface():
    points, triangles = flat(2, 2)
    kept, around = [], [0, 1, 2, 5, 8, 7, 6, 3]

    for loop in (around, around[::-1]):
        _, cut = _cut(points, triangles, [loop])
        kept.append(numpy.array_equal(cut, triangles))

    assert kept == [True, False]
