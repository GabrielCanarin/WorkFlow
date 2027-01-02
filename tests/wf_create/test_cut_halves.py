import numpy
import pytest

from wf_create.core.mirror import Plane
from wf_create.reflow.cuts.halves import kept_side_twice
from wf_create.reflow.quad_mesh import QuadMesh
from wf_create.services.surface_topology import counted_edges

pytestmark = pytest.mark.blender

MIRROR = Plane(0, 0.0)


def sheet(places: list[float]) -> QuadMesh:
    # Three rows of quads whose columns are at those places.
    x, y = numpy.meshgrid(places, numpy.arange(4.0), indexing="ij")
    points = numpy.stack((x, y, numpy.zeros_like(x)), axis=2).reshape(-1, 3)
    corner = (numpy.arange(len(places) - 1)[:, None] * 4 + numpy.arange(3)).reshape(-1)
    return QuadMesh(points, numpy.stack((corner, corner + 4, corner + 5, corner + 1), axis=1))


def columns(mesh: QuadMesh) -> list[float]:
    return numpy.unique(mesh.points[:, 0].round(6)).tolist()


def test_kept_side_twice_makes_the_other_side_its_image():
    mesh = kept_side_twice(sheet([-2.3, -0.7, 0, 1, 2]), MIRROR)

    assert columns(mesh) == [-2, -1, 0, 1, 2]
    assert len(mesh.quads) == 12
    assert counted_edges(mesh.quads)[1].max() == 2


def test_kept_side_twice_keeps_the_side_of_the_mirror_that_is_made():
    mesh = kept_side_twice(sheet([-2.3, -0.7, 0, 1, 2]), Plane(0, 0.0, side=-1))

    assert columns(mesh) == [-2.3, -0.7, 0, 0.7, 2.3]


def test_kept_side_twice_joins_no_narrow_column_beside_the_mirror():
    mesh = kept_side_twice(sheet([-2, -1, 0, 5e-4, 2]), MIRROR)

    assert columns(mesh) == [-2, -5e-4, 0, 5e-4, 2]
    assert len(mesh.quads) == 12
    assert counted_edges(mesh.quads)[1].max() == 2


def test_kept_side_twice_leaves_a_mesh_whose_quads_go_over_the_mirror():
    mesh = sheet([-2, -0.5, 0.4, 2])

    assert kept_side_twice(mesh, MIRROR) is mesh
