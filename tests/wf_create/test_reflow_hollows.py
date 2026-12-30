import numpy
import pytest
from quad_doubles import needs_engine
from reflow_blocks import block_of, cells, handles
from reflow_tubes import capsule, shape_of

from wf_create.reflow.quad_mesh import QuadMesh, edge_uses
from wf_create.reflow.rows.knots import without_knots
from wf_create.reflow.rows.pits import without_pits
from wf_create.reflow.rows.tongues import with_level_tongue
from wf_create.reflow.rows.tunnels import without_tunnels
from wf_create.reflow.shape import Shape

pytestmark = [pytest.mark.blender, needs_engine]

BLOCK = cells((-4, 5), (-4, 5), (0, 5))
TUNNEL = cells((0, 1), (0, 1), (0, 5))
PIT = cells((0, 1), (0, 1), (2, 5))


def everywhere(mesh: QuadMesh) -> numpy.ndarray:
    return numpy.ones(len(mesh.points), dtype=bool)


def depth_of_the_pit(mesh: QuadMesh) -> float:
    # The walls of the block are farther from its middle than those of the pit.
    points = mesh.points[numpy.unique(mesh.quads)]
    off_the_walls = numpy.abs(points[:, :2] - 0.5).max(axis=1) < 2
    return 5 - points[off_the_walls & (points[:, 2] > 0), 2].min()


def is_closed(mesh: QuadMesh) -> bool:
    return bool((edge_uses(mesh.quads)[1] == 2).all())


def test_without_tunnels_of_a_closed_block_changes_nothing():
    mesh = block_of(BLOCK)

    after, gone = without_tunnels(mesh, everywhere(mesh), 1.0)

    assert after is mesh
    assert gone == []


def test_without_tunnels_takes_the_wall_out_and_caps_both_ends():
    mesh = block_of(BLOCK - TUNNEL)

    after, (wall,) = without_tunnels(mesh, everywhere(mesh), 1.0)

    assert handles(mesh) == 1
    assert handles(after) == 0
    assert is_closed(after)
    assert numpy.abs(wall[:, :, 0] - 0.5).max() == 0.5


def test_without_tunnels_leaves_one_alone_that_is_not_inside():
    mesh = block_of(BLOCK - TUNNEL)

    after, _ = without_tunnels(mesh, mesh.points[:, 0] < -2, 1.0)

    assert after is mesh


def test_without_tunnels_leaves_an_open_border_open():
    mesh = block_of(BLOCK - TUNNEL)
    corner = mesh.points[mesh.quads].max(axis=1).tolist().index([-3, -3, 5])
    open_mesh = QuadMesh(mesh.points, numpy.delete(mesh.quads, corner, axis=0))

    after, gone = without_tunnels(open_mesh, everywhere(mesh), 1.0)

    assert len(gone) == 1
    assert (edge_uses(after.quads)[1] == 1).sum() == 4


def test_without_pits_closes_a_deep_one_at_its_mouth():
    mesh = block_of(BLOCK - PIT)

    after, gone = without_pits(mesh, everywhere(mesh), 1.0)

    assert len(gone) == 1
    assert is_closed(after)
    assert depth_of_the_pit(after) <= 1


def test_without_pits_of_a_block_without_any_changes_nothing():
    mesh = block_of(BLOCK)

    after, gone = without_pits(mesh, everywhere(mesh), 1.0)

    assert after is mesh
    assert gone == []


def test_without_pits_goes_on_when_two_mouths_share_a_corner():
    beside = cells((1, 2), (1, 2), (2, 5))
    mesh = block_of(BLOCK - PIT - beside)

    after, _ = without_pits(mesh, everywhere(mesh), 1.0)

    assert (edge_uses(after.quads)[1] != 2).sum() <= (edge_uses(mesh.quads)[1] != 2).sum()


def test_with_level_tongue_of_a_flat_block_is_none():
    mesh = block_of(BLOCK)

    assert with_level_tongue(mesh, everywhere(mesh), shape_of(mesh), 1.0) is None


def test_without_knots_gives_a_shape_with_two_alike_sides_back():
    mesh = capsule()
    shape = shape_of(mesh, mirror=0.0)

    after, outside = without_knots(shape, mesh)

    assert after is mesh
    assert outside is shape


def test_without_knots_closes_the_pit_of_one_side_without_guides():
    mesh = block_of(BLOCK - PIT)
    whole = shape_of(mesh, mirror=0.5)
    shape = Shape(
        points=whole.points,
        triangles=whole.triangles,
        quad=whole.quad,
        guides=[],
        mirror=whole.mirror,
        unlike=numpy.array([[0.5, 0.5, 3.0]]),
    )

    after, outside = without_knots(shape, mesh)

    assert is_closed(after)
    assert depth_of_the_pit(after) <= 1
    assert len(outside.triangles) < len(shape.triangles)
