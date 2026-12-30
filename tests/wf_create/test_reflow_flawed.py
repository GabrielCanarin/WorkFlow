# The finish given meshes that no artist would make: vertices in one place, vertices without a quad,
# loose pieces, guides without a length.
import numpy
import pytest
from quad_doubles import needs_engine
from reflow_tubes import capsule, cube, dented, irregular, moved, ring_at, shape_of, together

from wf_create.reflow.polish.marks import Judge
from wf_create.reflow.polish.search import with_fewer_irregular
from wf_create.reflow.quad_mesh import QuadMesh
from wf_create.reflow.rows import untangled as untangling
from wf_create.reflow.rows.followed import followed
from wf_create.reflow.rows.refill import refilled
from wf_create.reflow.rows.straighten import straightened
from wf_create.reflow.rows.strips import rejoined
from wf_create.reflow.rows.untangled import untangled
from wf_create.services.polylines import Line

pytestmark = [pytest.mark.blender, needs_engine]

DENTS = [(0, 12.5), (90, 9.5), (180, 14.5)]
NOWHERE = Line(numpy.zeros((2, 3)), False)


def fallen_together(mesh: QuadMesh, reach: float) -> QuadMesh:
    # Everything near an irregular vertex of the tube lies on it.
    points = mesh.points.copy()
    for vertex in irregular(mesh):
        place = mesh.points[vertex]
        if 8 < place[2] < 16:
            points[numpy.linalg.norm(mesh.points - place, axis=1) < reach] = place
    return QuadMesh(points, mesh.quads)


def with_an_edge_of_no_length() -> tuple[QuadMesh, float]:
    # And the height of that edge.
    mesh = capsule()
    points, quad = mesh.points.copy(), mesh.quads[len(mesh.quads) // 2]
    points[quad[1]] = points[quad[0]]
    return QuadMesh(points, mesh.quads), float(points[quad[0], 2])


def with_loose_vertices(mesh: QuadMesh) -> QuadMesh:
    return QuadMesh(numpy.concatenate((mesh.points, numpy.zeros((5, 3)))), mesh.quads)


def with_a_box_through_its_wall(mesh: QuadMesh) -> QuadMesh:
    box, wall = cube(1), mesh.points[:, 0].max()
    beside = (wall, *mesh.points[:, 1:].mean(axis=0))
    return together(
        mesh, moved(QuadMesh(1.3 * (box.points - box.points.mean(0)), box.quads), beside)
    )


@pytest.mark.parametrize("step", [with_fewer_irregular, refilled, rejoined])
@pytest.mark.parametrize("reach", [2.2, 3.2, 5.0])
def test_steps_with_many_vertices_in_one_place_give_places_that_exist(step, reach):
    mesh = fallen_together(dented(capsule(), DENTS), reach)

    after = step(shape_of(capsule(), (ring_at(12),)), mesh)

    assert numpy.isfinite(after.points).all()


def test_followed_leaves_out_a_guide_without_a_length():
    mesh = capsule()

    found = followed(shape_of(mesh, (NOWHERE, ring_at(6))), mesh, 1.0)

    assert set(mesh.points[found.edges][:, :, 2].ravel()) == {6}


def test_followed_leaves_out_an_edge_without_a_length():
    mesh, height = with_an_edge_of_no_length()

    with numpy.errstate(all="raise"):
        found = followed(shape_of(capsule(), (ring_at(height),)), mesh, 1.0)

    ends = mesh.points[found.edges]
    assert len(ends)
    assert numpy.linalg.norm(ends[:, 1] - ends[:, 0], axis=1).min() > 0


def test_mark_with_an_edge_without_a_length_is_a_lower_number():
    mesh, _ = with_an_edge_of_no_length()
    judge = Judge(shape_of(capsule()))

    with numpy.errstate(all="raise"):
        mark = judge.mark(mesh)

    assert 0 < mark < judge.mark(capsule())


def test_straightened_of_two_pieces_leaves_out_vertices_without_a_quad():
    mesh = together(cube(), moved(capsule(), (30, 0, 0)))

    after = straightened(shape_of(mesh), with_loose_vertices(mesh))

    assert len(after.points) == len(mesh.points)


def test_untangled_with_a_loose_piece_through_a_wall_goes_on():
    mesh = with_a_box_through_its_wall(cube(4))

    after = untangled(mesh, shape_of(cube(4)).walls, 1.0)

    assert numpy.isfinite(after.points).all()


def test_untangled_ends_when_no_skin_leaves_fewer_faults(monkeypatch):
    rounds = []

    def of_no_use(part, *_given):
        rounds.append(part)
        assert len(rounds) < 10
        return part.mesh.points

    monkeypatch.setattr(untangling, "_best_skin", of_no_use)
    mesh = with_a_box_through_its_wall(cube(4))

    after = untangled(mesh, shape_of(cube(4)).walls, 1.0)

    assert numpy.array_equal(after.points, mesh.points)
