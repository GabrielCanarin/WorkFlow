import tracemalloc

import numpy
import pytest
from quad_doubles import needs_engine
from reflow_blocks import block_of, cells
from reflow_tubes import capsule

from wf_create.reflow.quad_mesh import edge_uses
from wf_create.reflow.rows.discs import DiscLimits, discs
from wf_create.reflow.rows.ring_grid import ring_grid

pytestmark = pytest.mark.blender

LIMITS = DiscLimits(
    rounds=12, most_quads=250, longest_rim=26, fewest_in_rim=4, most_in_rim=18, surplus=1.7
)


def outline(columns: int, rows: int) -> numpy.ndarray:
    # Round a rectangle of unit steps.
    corners = numpy.array([(0, 0), (columns, 0), (columns, rows), (0, rows)], dtype=float)
    steps = (columns, rows, columns, rows)
    places = [
        corner + numpy.linspace(0, 1, count, endpoint=False)[:, None] * (after - corner)
        for corner, after, count in zip(corners, numpy.roll(corners, -1, 0), steps, strict=True)
    ]
    return numpy.column_stack((numpy.concatenate(places), numpy.zeros(2 * (columns + rows))))


def test_ring_grid_finds_the_corners_of_a_rectangle():
    ring = outline(5, 3)

    grid = ring_grid(ring, 1.0)

    assert len(grid.quads) == 15
    inside = {(x, y, 0) for x in range(1, 5) for y in range(1, 3)}
    assert {tuple(place) for place in grid.inside.round(9).tolist()} == inside


def test_ring_grid_never_joins_what_is_joined_already():
    # The best grid over two squares has its one inner edge from 1 to 4.
    ring = outline(2, 1)

    grid = ring_grid(ring, 1.0, {(1, 4), (4, 1)})

    edges = edge_uses(grid.quads)[0].tolist()
    assert [1, 4] not in edges


def test_ring_grid_is_none_when_every_grid_would_join_again():
    ring = outline(2, 1)
    across = [(0, 3), (1, 4), (2, 5)]

    assert ring_grid(ring, 1.0, {*across, *(pair[::-1] for pair in across)}) is None


@needs_engine
def test_discs_finds_a_finger_on_a_block():
    mesh = block_of(cells((-5, 6), (-5, 6), (0, 4)) | cells((0, 1), (0, 1), (4, 9)))

    best, *_ = discs(mesh, numpy.ones(len(mesh.points), dtype=bool), 1.0, LIMITS)

    assert best.surplus > LIMITS.surplus
    assert mesh.points[mesh.quads[best.quads]][:, :, 2].max() == 9


@needs_engine
def test_discs_of_a_small_mesh_take_little_memory():
    mesh = capsule()
    tracemalloc.start()

    discs(mesh, numpy.ones(len(mesh.points), dtype=bool), 1.0, LIMITS)

    most = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert most < 1_000_000
