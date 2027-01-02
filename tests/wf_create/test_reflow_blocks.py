import numpy
import pytest

from wf_create.reflow.tubes.blocks import block_over, capped, rim_of_block

pytestmark = pytest.mark.blender


def sides_of(ring: list[int]) -> list[tuple[int, int]]:
    return list(zip(ring, [*ring[1:], ring[0]], strict=True))


def test_rim_of_block_goes_once_round_from_corner_to_corner():
    rows, columns = rim_of_block(2, 3)

    steps = numpy.abs(numpy.roll(rows, -1) - rows) + numpy.abs(numpy.roll(columns, -1) - columns)
    assert (steps == 1).all()
    assert len(set(zip(rows.tolist(), columns.tolist(), strict=True))) == 10


@pytest.mark.parametrize(("edges", "inside"), [(8, 1), (10, 2), (16, 9), (6, 0)])
def test_block_over_closes_a_ring_with_quads(edges, inside):
    ring = list(range(100, 100 + edges))

    quads, count = block_over(ring, 200)

    sides = [side for quad in quads.tolist() for side in sides_of(quad)]
    open_sides = {(one, other) for one, other in sides if (other, one) not in sides}
    assert open_sides == set(sides_of(ring))
    assert count == inside
    assert set(quads.ravel().tolist()) == {*ring, *range(200, 200 + inside)}


@pytest.mark.parametrize(("edges", "inside"), [(4, 0), (6, 0), (8, 1), (12, 4)])
def test_capped_fills_a_ring_level_with_it(edges, inside):
    angles = numpy.arange(edges) * 2 * numpy.pi / edges
    places = numpy.stack((numpy.cos(angles), numpy.sin(angles), numpy.full(edges, 3.0)), axis=1)

    middle, quads = capped(numpy.arange(100, 100 + edges), places, 200)

    sides = [side for quad in quads.tolist() for side in sides_of(quad)]
    open_sides = {(one, other) for one, other in sides if (other, one) not in sides}
    # It runs against the ring, as what stands on that does.
    assert open_sides == set(sides_of(list(range(100, 100 + edges))[::-1]))
    assert len(middle) == inside
    assert middle[:, 2] == pytest.approx(3)
    assert (numpy.linalg.norm(middle[:, :2], axis=1) < 1).all()
