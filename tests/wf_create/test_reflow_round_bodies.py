import pytest
from quad_doubles import needs_engine
from reflow_posts import QUAD, is_sound, level_line, post, slab

from wf_create.reflow.quad_mesh import QuadMesh
from wf_create.reflow.shape import Shape
from wf_create.reflow.tubes.round_bodies import with_round_bodies
from wf_create.services.surface_topology import halves

pytestmark = [pytest.mark.blender, needs_engine]

TOP_LINE = level_line(7.0)


def shape_of(mesh: QuadMesh, lines=()) -> Shape:
    return Shape(mesh.points, halves(mesh.quads), QUAD, list(lines))


def heights_of(mesh: QuadMesh) -> set[float]:
    return set(mesh.points[:, 2].round(2).tolist())


@pytest.fixture(scope="module")
def shape():
    return shape_of(post(4), [TOP_LINE])


def test_with_round_bodies_makes_leaning_rows_level(shape):
    mesh = post(lean=0.4)

    after = with_round_bodies(shape, mesh, 0, len(mesh.quads))

    assert is_sound(after)
    # One height for each row instead of one for each vertex.
    assert len(heights_of(mesh)) > 150
    assert len(heights_of(after)) < 60


def test_with_round_bodies_lays_higher_rows_where_the_count_is_passed(shape):
    mesh = post(lean=0.4)

    usual, higher = (with_round_bodies(shape, mesh, tubes, len(mesh.quads)) for tubes in (0, 400))

    assert len(higher.quads) < len(usual.quads)


def test_with_round_bodies_gives_back_a_body_nothing_turns_in():
    mesh = slab()

    assert with_round_bodies(shape_of(mesh), mesh, 0, len(mesh.quads)) is mesh
