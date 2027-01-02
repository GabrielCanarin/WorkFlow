import numpy
import pytest
from quad_sheets import quad_sheet

from wf_create.core.mirror import Plane
from wf_create.reflow.cuts.unfolded import unfolded
from wf_create.reflow.quad_mesh import QuadMesh, edge_uses
from wf_create.services.surface_fit import folded_vertices
from wf_create.services.surface_grid import Grid

pytestmark = pytest.mark.blender

HALF, MIDDLE = 4, Plane(0, 0.0)


def sheet() -> QuadMesh:
    points, quads = quad_sheet(2 * HALF, 5)
    return QuadMesh(points - (HALF, 0, 0), quads)


def vertex_at(mesh: QuadMesh, x: float, y: float) -> int:
    return int(numpy.linalg.norm(mesh.points - (x, y, 0), axis=1).argmin())


def folded_at_the_mirror(mesh: QuadMesh, steps: int, aside: float = 0.0) -> QuadMesh:
    # As the engine leaves it: so many vertices of the border on each side of the mirror are one
    # with their reflections, and lie on the mirror below the middle one.
    points, names = mesh.points.copy(), numpy.arange(len(mesh.points))
    for step in range(1, steps + 1):
        one, other = (vertex_at(mesh, side * step, 0) for side in (-1, 1))
        names[other] = one
        points[one] = aside, -0.1 * step, 0
    return QuadMesh(points, names[mesh.quads])


def border_of(mesh: QuadMesh) -> numpy.ndarray:
    edges, uses = edge_uses(mesh.quads)
    return numpy.unique(edges[uses == 1])


@pytest.mark.parametrize("steps", [1, 2, 3])
def test_unfolded_border_has_all_its_vertices_on_both_sides(steps):
    whole = sheet()
    folded = folded_at_the_mirror(whole, steps)

    made = unfolded(folded, MIDDLE)

    assert len(border_of(made)) == len(border_of(whole)) == len(border_of(folded)) + 2 * steps
    grid = Grid.of(made.quads, len(made.points))
    assert not ((grid.valence == 2) & ~grid.border).any()
    assert not folded_vertices(made.points, made.quads).any()


def test_unfolded_border_goes_from_the_mirror_to_where_it_was():
    made = unfolded(folded_at_the_mirror(sheet(), 2), MIDDLE)

    low = made.points[border_of(made)]
    low = low[(abs(low[:, 0]) <= 3) & (low[:, 1] < 0.5)]
    across = numpy.sort(low[:, 0])
    assert across == pytest.approx([-3, -2, -1, 0, 1, 2, 3])


def test_unfolded_middle_is_on_the_mirror_when_the_fold_is_beside_it():
    made = unfolded(folded_at_the_mirror(sheet(), 1, aside=0.1), MIDDLE)

    assert made.points[vertex_at(made, 0, -0.1)][0] == 0


def test_unfolded_narrow_quads_stay_on_their_side_of_the_mirror():
    whole = sheet()
    folded = folded_at_the_mirror(whole, 1, aside=0.25)
    beside = numpy.abs(whole.points[:, 0]) == 1
    beside[vertex_at(folded, 0.25, -0.1)] = False
    folded.points[beside, 0] *= 0.2

    made = unfolded(folded, MIDDLE)

    across = made.points[made.quads][:, :, 0]
    assert ((across >= 0).all(axis=1) | (across <= 0).all(axis=1)).all()


def test_unfolded_leaves_a_border_without_a_fold():
    whole = sheet()

    assert unfolded(whole, MIDDLE) is whole


def test_unfolded_leaves_a_split_quad_far_from_the_border():
    whole = sheet()
    quad = whole.quads[vertex_at(whole, 0, 2) // 6 * 5 + 2].tolist()
    middle = len(whole.points)
    halved = [[quad[0], quad[1], quad[2], middle], [quad[0], middle, quad[2], quad[3]]]
    quads = [each for each in whole.quads.tolist() if each != quad]
    points = numpy.concatenate((whole.points, whole.points[quad].mean(axis=0)[None]))
    split = QuadMesh(points, numpy.array(quads + halved))

    assert unfolded(split, MIDDLE) is split
