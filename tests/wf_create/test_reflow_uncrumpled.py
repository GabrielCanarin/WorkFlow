from itertools import islice

import numpy
import pytest
from quad_doubles import needs_engine
from reflow_blocks import two_sheets, with_one_through
from reflow_tubes import RADIUS, ROWS, capsule, moved, open_tube, shape_of

from wf_create.reflow.native import folded_points
from wf_create.reflow.quad_mesh import QuadMesh
from wf_create.reflow.rows.come_out import come_out
from wf_create.reflow.rows.mended import mended
from wf_create.reflow.rows.uncrumpled import uncrumpled
from wf_create.reflow.rows.untangled import _places, untangled
from wf_create.reflow.rows.walls import Walls
from wf_create.services.surface_topology import triangle_tree

pytestmark = [pytest.mark.blender, needs_engine]


def folded_over(mesh: QuadMesh) -> QuadMesh:
    # One vertex halfway up goes past the next two rows and out: its quads lie back on the others.
    points = mesh.points.copy()
    middle = int(numpy.linalg.norm(points - [RADIUS, 0, ROWS / 2], axis=1).argmin())
    points[middle] += [0.1, 0, 2.4]
    return QuadMesh(points, mesh.quads)


def crossings(mesh: QuadMesh) -> int:
    return len(Walls(mesh.quads).crossings(mesh.points))


def test_uncrumpled_of_an_even_mesh_gives_it_back():
    mesh = capsule()

    assert uncrumpled(mesh, mesh.points, (mesh.points, mesh.quads[:, :3]), 1.0) is mesh


def test_uncrumpled_hands_the_fold_back_and_keeps_the_rest():
    mesh, shape = capsule(), shape_of(capsule())
    crumpled = folded_over(moved(mesh, (0, 0, 0.1)))

    after = uncrumpled(crumpled, mesh.points, (shape.points, shape.triangles), 1.0)

    assert folded_points(crumpled).any()
    assert not folded_points(after).any()
    low = mesh.points[:, 2] < ROWS / 4
    assert after.points[low].tolist() == crumpled.points[low].tolist()


def test_mended_of_walls_that_do_not_cross_gives_the_mesh_back():
    mesh = two_sheets(0.5)

    assert mended(mesh, shape_of(mesh).walls, 1.0) is mesh


@pytest.mark.parametrize("step", [mended, untangled])
def test_crossing_walls_come_apart(step):
    mesh = two_sheets(0.5)
    crossed = QuadMesh(with_one_through(mesh), mesh.quads)

    after = step(crossed, shape_of(mesh).walls, 1.0)

    assert crossings(crossed) > 0
    assert crossings(after) == 0


def test_mended_with_room_takes_thin_walls_farther_apart():
    # The lower wall is wavy and comes near the upper one at every other row.
    mesh = two_sheets(0.3)
    lower = mesh.points[:, 2] < 0
    close = mesh.points.copy()
    close[lower, 2] = -0.1 - 0.2 * (close[lower, 0] % 2)

    after = mended(QuadMesh(close, mesh.quads), shape_of(mesh).walls, 1.0, room=0.2)

    gaps = after.points[~lower, 2] - after.points[lower, 2]
    assert gaps.min() > 0.15


def test_come_out_of_a_good_mesh_changes_no_quad():
    tube = open_tube()
    shape = shape_of(tube)
    tree = triangle_tree(shape.points, shape.triangles)

    after = come_out(shape, tube, tube, tree)

    assert after.quads.tolist() == tube.quads.tolist()
    assert not folded_points(after).any()


def test_places_of_a_mesh_without_any_size_come_to_an_end():
    wrong = numpy.array([(0, 1), (1, 1)])
    quads = numpy.array([(0, 1, 2, 3), (1, 2, 3, 4)])

    places = list(islice(_places(numpy.zeros((5, 3)), quads, wrong, 0.0), 3))

    assert [len(pairs) for _, pairs in places] == [1, 1]
