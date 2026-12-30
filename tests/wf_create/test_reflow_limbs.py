import numpy
import pytest
from quad_doubles import needs_engine
from reflow_tubes import (
    COLUMNS,
    bottle,
    cube,
    dented,
    irregular,
    mirrored,
    moved,
    ring_at,
    shape_of,
    together,
    with_a_hole,
)

from wf_create.reflow.limbs import ease
from wf_create.reflow.limbs.limbs import ringed_limbs
from wf_create.reflow.limbs.skin import Skin
from wf_create.reflow.quad_mesh import QuadMesh, edge_uses, edges_of
from wf_create.services.polylines import Line, point_tree
from wf_create.services.surface_topology import grown

pytestmark = [pytest.mark.blender, needs_engine]

DENTS = [(20, 5), (110, 9), (200, 14), (290, 18)]
# Beside the plane x = 0, so that nothing is alike on both sides of it.
ASIDE = (12, 0, 0)


@pytest.fixture(autouse=True)
def nothing_to_finish(monkeypatch):
    monkeypatch.setattr(ease, "finished", lambda _shape, mesh, **_: mesh)


def border_of(mesh: QuadMesh) -> numpy.ndarray:
    edges, uses = edge_uses(mesh.quads)
    return mesh.points[numpy.unique(edges[uses == 1])]


def aside(mesh: QuadMesh) -> QuadMesh:
    return moved(mesh, ASIDE)


def test_ringed_limbs_lays_a_neck_again_without_its_irregular_vertices():
    mesh = aside(dented(bottle(), DENTS))

    after = ringed_limbs(shape_of(aside(bottle(3))), mesh)

    assert len(irregular(mesh)) == 8 + 3 * len(DENTS)
    assert len(irregular(after)) == 8
    assert set(edge_uses(after.quads)[1].tolist()) == {2}


def test_ringed_limbs_leaves_the_body_as_it_is():
    mesh = aside(dented(bottle(), DENTS))
    body = mesh.points[mesh.points[:, 2] < -3]

    after = ringed_limbs(shape_of(aside(bottle(3))), mesh)

    assert after.points[after.points[:, 2] < -3].tolist() == body.tolist()


@pytest.mark.parametrize("mesh", [cube(), aside(bottle())])
def test_ringed_limbs_with_nothing_to_win_gives_the_mesh_back(mesh):
    assert ringed_limbs(shape_of(mesh), mesh) is mesh


def test_ringed_limbs_puts_a_row_on_a_line_that_goes_round():
    line = Line(ring_at(11.4).points + ASIDE, True)

    after = ringed_limbs(shape_of(aside(bottle(3)), guides=(line,)), aside(dented(bottle(), DENTS)))

    on_line = numpy.abs(after.points[:, 2] - 11.4) < 0.01
    assert on_line.sum() == COLUMNS


def test_ringed_limbs_lays_both_sides_alike():
    one = aside(dented(bottle(), DENTS))
    surface = aside(bottle(3))

    after = ringed_limbs(
        shape_of(together(surface, mirrored(surface)), mirror=0.0), together(one, mirrored(one))
    )

    assert len(irregular(after)) == 16
    places = point_tree(after.points)
    across = [places.find(place)[2] for place in (after.points * [-1, 1, 1]).tolist()]
    assert max(across) == pytest.approx(0, abs=1e-4)


def test_ringed_limbs_of_a_shape_a_hundred_times_as_small_is_the_same():
    mesh, surface = aside(dented(bottle(), DENTS)), aside(bottle(3))
    small = QuadMesh(mesh.points / 100, mesh.quads)

    after = ringed_limbs(shape_of(QuadMesh(surface.points / 100, surface.quads), quad=0.01), small)

    assert after.quads.tolist() == ringed_limbs(shape_of(surface), mesh).quads.tolist()


def test_ringed_limbs_keeps_an_open_border_where_it_is():
    # A hole right beside the rows that are laid again.
    mesh = aside(with_a_hole(dented(bottle(), DENTS), 100, 1.5))

    after = ringed_limbs(shape_of(aside(bottle(3))), mesh)

    assert len(irregular(after)) < len(irregular(mesh))
    assert sorted(border_of(after).tolist()) == sorted(border_of(mesh).tolist())


def test_ringed_limbs_holds_though_three_quads_share_an_edge_elsewhere():
    x, y, z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
    ends = numpy.array([(0, 0, 0), x, (-1, 0, 0), z], dtype=float)
    fin = QuadMesh(
        numpy.concatenate((ends, ends + y)), numpy.array([[0, 1, 5, 4], [2, 0, 4, 6], [0, 4, 7, 3]])
    )
    fin = moved(fin, (12, 0, 60))
    mesh = together(aside(dented(bottle(), DENTS)), fin)

    after = ringed_limbs(shape_of(together(aside(bottle(3)), fin)), mesh)

    assert len(after.quads) > len(mesh.quads)


def test_ringed_limbs_evens_all_of_three_rows_round_the_new_ones(monkeypatch):
    told = []
    monkeypatch.setattr(Skin, "evened", lambda _, mesh, moving: told.append(moving) or mesh)
    mesh = aside(dented(bottle(), DENTS))

    after = ringed_limbs(shape_of(aside(bottle(3))), mesh)

    before = set(map(tuple, mesh.points.tolist()))
    new = numpy.array([tuple(point) not in before for point in after.points.tolist()])
    around = grown(new, edges_of(after.quads), 3)
    assert told[0].tolist() == numpy.flatnonzero(around).tolist()
