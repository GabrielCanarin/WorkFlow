import math

import pytest
from surface_shapes import flat

from wf_create.services.surface_paths import Roads, cheapest_path

SIDE = 10


@pytest.fixture
def roads() -> Roads:
    # A square of streets, without the diagonals.
    points, _ = flat(SIDE, SIDE)
    across = SIDE + 1
    neighbours = [
        [
            other * across + one
            for other, one in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))
            if 0 <= other <= SIDE and 0 <= one <= SIDE
        ]
        for x in range(across)
        for y in range(across)
    ]
    return Roads(points.tolist(), neighbours)


def test_cheapest_path_goes_around_what_is_dear(roads):
    costs = [1.0] * len(roads.points)
    costs[5] = 50.0

    path = cheapest_path(roads, 0, SIDE, costs, 1000)

    assert (path[0], path[-1], len(path)) == (0, SIDE, SIDE + 3)
    assert 5 not in path


@pytest.mark.parametrize(("dearest", "found"), [(9.9, False), (10, True), (math.inf, True)])
def test_cheapest_path_gives_up_when_every_way_is_too_dear(roads, dearest, found):
    costs = [1.0] * len(roads.points)

    path = cheapest_path(roads, 0, SIDE, costs, 1000, dearest)

    assert (path is not None) == found


def test_cheapest_path_looks_only_towards_the_goal(roads):
    # A straight way needs one look for each of its vertices.
    costs = [1.0] * len(roads.points)

    assert cheapest_path(roads, 0, SIDE, costs, SIDE + 1) == list(range(SIDE + 1))
