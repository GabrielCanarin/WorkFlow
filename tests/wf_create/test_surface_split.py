import numpy
import pytest
from surface_shapes import cube, flat

from wf_create.services.surface_split import split_edges, split_long_edges
from wf_create.services.surface_topology import Surface

pytestmark = pytest.mark.blender


def longest_edge(surface: Surface) -> float:
    ends = surface.points[surface.edges.pairs]
    return float(numpy.linalg.norm(ends[:, 0] - ends[:, 1], axis=1).max())


@pytest.mark.parametrize("longest", [0.3, 1.1, 2.5])
def test_split_long_edges_keeps_the_shape_whole(longest):
    box = cube(1)

    split = split_long_edges(box, longest)

    assert longest_edge(split) <= longest
    assert split.areas.sum() == pytest.approx(24)
    assert numpy.abs(split.points).max(axis=1) == pytest.approx(1)
    assert (split.normals * split.points[split.triangles[:, 0]]).sum(axis=1) == pytest.approx(1)
    assert not len(split.edges.border)


def test_split_long_edges_splits_only_the_long_ones():
    points, triangles = flat(4, 4)
    points[points[:, 0] == 4, 0] = 8

    split = split_long_edges(Surface.of(points, triangles), 1.5)

    kept = {
        tuple(corner)
        for corner in points[triangles[points[triangles][:, :, 0].max(1) < 4]]
        .reshape(-1, 3)
        .tolist()
    }
    assert kept <= {tuple(point) for point in split.points.tolist()}
    assert (split.points[:, 0] <= 3).sum() == (points[:, 0] <= 3).sum()


def test_split_long_edges_leaves_a_fine_surface_as_it_is():
    box = cube(20)

    assert split_long_edges(box, 1) is box


def test_split_edges_gives_up_on_what_never_gets_short_enough():
    points, triangles = flat(1, 1)

    split, _ = split_edges(points, triangles, lambda first, second: (first + second)[:, 0] == 0)

    assert (split[:, 0] == 0).sum() > 1000
    assert (split[:, 0] == 1).sum() == 2
