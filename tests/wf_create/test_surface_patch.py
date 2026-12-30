import math

import numpy
import pytest
from near_twins import egg, egg_ring, on_the_knob, ring_with_a_knob
from surface_shapes import flat
from test_surface_coarse import ring as ring_of_quads

from wf_create.services.surface_gaps import border_loops
from wf_create.services.surface_patch import (
    Given,
    _evened,
    _without_pinches,
    openings,
    patches,
    put_back,
    taken_out,
    with_room,
)
from wf_create.services.surface_split import Sides
from wf_create.services.surface_topology import Surface, surface_edges

pytestmark = pytest.mark.blender

QUAD = math.sqrt(4 * math.pi**2 * 0.4 / 2_048)


def grid(across: int, along: int) -> numpy.ndarray:
    corner = (numpy.arange(across)[:, None] * (along + 1) + numpy.arange(along)).reshape(-1)
    return numpy.stack((corner, corner + along + 1, corner + along + 2, corner + 1), axis=1)


def test_taken_out_squares_a_ragged_part_off():
    quads = grid(12, 12)
    chosen = numpy.zeros((12, 12), dtype=bool)
    chosen[3:7, 3:7] = True
    chosen[3, 3] = chosen[6, 5] = False

    out = taken_out(quads, chosen.ravel()).reshape(12, 12)

    assert out[3:7, 3:7].all()
    assert out.sum() == 16


def test_taken_out_leaves_an_outline_that_never_touches_itself():
    quads = grid(12, 12)
    chosen = numpy.zeros((12, 12), dtype=bool)
    chosen[2:4, 2:4] = chosen[4:6, 4:6] = True

    out = taken_out(quads, chosen.ravel())

    uses = numpy.bincount(surface_edges(quads[~out]).border.ravel())
    assert uses.max() == 2


def block(low: int, high: int, side: int = 20) -> numpy.ndarray:
    chosen = numpy.zeros((side, side), dtype=bool)
    chosen[low:high, low:high] = True
    return chosen


@pytest.mark.parametrize(
    ("chosen", "expected"),
    [
        (block(9, 11), block(7, 13)),
        (block(3, 17) & ~block(8, 12), block(3, 17)),
        (block(6, 14), block(6, 14)),
    ],
    ids=["small opening", "small island", "large opening"],
)
def test_with_room_leaves_openings_the_engine_can_lay_quads_round(chosen, expected):
    quads = grid(20, 20)
    own = numpy.isin(numpy.arange(441), border_loops(quads)[0])

    out = with_room(quads, chosen.ravel(), own).reshape(20, 20)

    assert (out == expected).all()


def test_put_back_returns_only_the_part_of_that_loop():
    quads = grid(12, 12)
    out = numpy.zeros((12, 12), dtype=bool)
    out[2:4, 2:4] = out[7:10, 7:10] = True
    loops = openings(quads[~out.ravel()], numpy.isin(numpy.arange(169), border_loops(quads)[0]))
    small = min(loops, key=len)

    left = put_back(quads, out.ravel(), [small]).reshape(12, 12)

    assert sorted(map(len, loops)) == [8, 12]
    assert left[7:10, 7:10].all()
    assert left.sum() == 9


def test_patches_cuts_the_knob_out_with_the_opening_as_its_border():
    points, quads = ring_of_quads(64, 32)
    points = egg(points)
    surface = ring_with_a_knob()
    out = taken_out(
        quads, on_the_knob(points[quads].mean(axis=1), 0.5) & (points[quads[:, 0], 0] > 0)
    )
    loops = openings(quads[~out], numpy.zeros(len(points), dtype=bool))
    apart = on_the_knob(egg_ring().points, 0.5) & (surface.points[:, 0] > 0)

    (patch,), unfit = patches(points, quads, out, surface, Given(QUAD, apart, loops))

    cut = Surface.of(patch.points, patch.triangles)
    (outline,) = border_loops(patch.triangles)
    rim = points[loops[0]]
    between = (rim + numpy.roll(rim, -1, axis=0)) / 2
    to_side = numpy.linalg.norm(patch.points[outline][:, None] - between, axis=2).min(axis=1)
    assert not unfit
    # The tip of the knob comes with it, facing out as it did.
    assert patch.points[:, 1].min() == pytest.approx(surface.points[:, 1].min())
    assert (cut.normals * cut.middles() * (1, 1, 0)).sum(axis=1) @ cut.areas > 0
    assert to_side.max() < 0.65 * QUAD


def test_without_pinches_ends_where_the_surface_itself_touches_in_one_point():
    points = numpy.array([(0, 0, 0), (0, 1, 0), (1, 0.5, 0), (2, 0, 0), (2, 1, 0)], dtype=float)
    surface = Surface.of(points, numpy.array([(0, 2, 1), (2, 3, 4)]))

    inside = _without_pinches(
        surface, numpy.array([True, False]), Sides.named(surface.triangles, len(surface.points))
    )

    assert inside.tolist() == [True, False]

    both = _without_pinches(
        surface, numpy.array([True, True]), Sides.named(surface.triangles, len(surface.points))
    )

    assert both.all()


def test_evened_comes_to_an_end_with_a_point_that_has_no_place():
    points, triangles = flat(8, 8)
    points[10] = numpy.nan

    after = _evened(points, triangles, points.copy(), 1.0)

    assert len(after) == len(points)
