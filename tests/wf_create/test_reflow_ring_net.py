import numpy
import pytest
from quad_doubles import needs_engine
from reflow_posts import is_closed, tube_of_net

from wf_create.reflow.tubes.ring_net import Ending, ring_net
from wf_create.services.surface_grid import Grid

pytestmark = [pytest.mark.blender, needs_engine]


def irregular(quads: numpy.ndarray) -> list[int]:
    # Inside, away from the first and the last ring.
    grid = Grid.of(quads, int(quads.max()) + 1)
    return sorted(grid.valence[(grid.valence != 4) & ~grid.border].tolist())


def test_ring_net_without_endings_is_a_regular_tube():
    net = ring_net(12, 5, [])

    assert len(net.quads) == 60
    assert len(net.last) == 12
    assert not irregular(net.quads)


@pytest.mark.parametrize("pairs", [1, 2, 3])
def test_ring_net_ends_the_spare_columns_in_one_block(pairs):
    net = ring_net(20, 9, [Ending(3, 0.5, pairs)])

    assert len(net.last) == 20 - 2 * pairs
    assert irregular(net.quads) == [3, 5]
    assert is_closed(tube_of_net(net, numpy.arange(10), 3))


def test_ring_net_has_no_room_for_two_endings_at_one_place():
    assert ring_net(20, 9, [Ending(3, 0.5, 2), Ending(3, 0.55, 2)]) is None


def test_evened_turns_the_free_rings_between_those_that_are_held():
    net = ring_net(8, 4, [])
    held = (net.rings == 0) | (net.rings == 4)
    net.turns[net.rings == 4] += 0.1

    evened = net.evened(held, 1.0)

    turned = evened.turns[evened.rings == 2] - numpy.arange(8) / 8
    assert turned == pytest.approx(0.05)
