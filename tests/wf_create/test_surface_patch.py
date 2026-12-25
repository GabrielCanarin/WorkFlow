import math

import numpy
import pytest
from near_twins import egg, egg_ring, on_the_knob, ring_with_a_knob
from test_surface_coarse import ring as ring_of_quads

from wf_create.services.surface_gaps import border_loops
from wf_create.services.surface_patch import Given, openings, patches, put_back, taken_out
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
