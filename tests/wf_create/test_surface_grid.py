import numpy

from wf_create.services.surface_grid import Grid

AROUND, ALONG = 4, 6


def closed_tube() -> numpy.ndarray:
    # Four quads round, and it ends where it begins.
    row, side = numpy.meshgrid(range(ALONG), range(AROUND), indexing="ij")
    corners = ((row, side), (row + 1, side), (row + 1, side + 1), (row, side + 1))
    named = [(i % ALONG) * AROUND + j % AROUND for i, j in corners]
    return numpy.stack(named, axis=-1).reshape(-1, 4)


def test_straight_on_leads_round_a_closed_tube():
    grid = Grid.of(closed_tube(), AROUND * ALONG)

    assert sorted(grid.straight_on) == list(range(grid.quads.size))


def test_straight_on_never_leads_two_sides_on_to_the_same_one():
    # A wall inside the tube gives its edges a third quad.
    quads = numpy.concatenate((closed_tube(), [[0, 1, 2, 3]]))

    onward = Grid.of(quads, AROUND * ALONG).straight_on

    onward = onward[onward >= 0]
    assert len(onward)
    assert len(numpy.unique(onward)) == len(onward)
