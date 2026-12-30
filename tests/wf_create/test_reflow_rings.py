import numpy
import pytest
from quad_doubles import needs_engine
from reflow_rings import (
    MIDDLE,
    both_sides,
    closed_rows_round,
    form_on,
    forms_of,
    open_edges,
    rows,
    sheet,
    valence,
)
from reflow_shapes import QUAD, SIDE, boss, knob, raised, surface_of

from wf_create.core.mirror import Plane
from wf_create.reflow.faults import faults
from wf_create.reflow.guides.form import Kind
from wf_create.reflow.quad_mesh import QuadMesh, edge_uses
from wf_create.reflow.rings import rings
from wf_create.reflow.rings.forms import Forms, soft_forms
from wf_create.reflow.rings.ground import Relaid
from wf_create.reflow.rings.rings import ringed_forms
from wf_create.reflow.shape import Shape

pytestmark = [pytest.mark.blender, needs_engine]

# What stands out, its kind, and how large its line is, in quads.
SWELL, BUSY = (boss, Kind.SOFT, 3.5), (knob, Kind.BUSY, 3.0)
# How far each of two sides lies from the plane between them.
ASIDE = 6
EACH = pytest.mark.parametrize(("profile", "kind", "radius"), [SWELL, BUSY])


def with_other_rows_across(profile, more: int) -> tuple[Shape, QuadMesh]:
    # Two alike sides, but so many more rows of quads on the one below zero.
    shape, _ = both_sides(*sheet(profile, ASIDE))
    count = SIDE // int(QUAD) + more
    points, quads = rows(count).points * SIDE / (count * QUAD), rows(count).quads
    points[:, 2] = profile(numpy.linalg.norm(points[:, :2] - MIDDLE, axis=1) / QUAD)
    own = sheet(profile, ASIDE)[1]
    points = numpy.concatenate((own.points, across(points, 0) - (ASIDE, 0, 0)))
    quads = numpy.concatenate((own.quads, quads[:, ::-1] + len(own.points)))
    return shape, QuadMesh(points, quads)


def without_quads(mesh: QuadMesh, middle: tuple[float, float], radius: float) -> QuadMesh:
    # radius: in quads.
    middles = mesh.points[mesh.quads].mean(axis=1)[:, :2]
    gone = numpy.linalg.norm(middles - middle, axis=1) < radius * QUAD
    return QuadMesh(mesh.points, mesh.quads[~gone])


def across(points: numpy.ndarray, mirror: float) -> numpy.ndarray:
    return points * [-1, 1, 1] + [2 * mirror, 0, 0]


def farthest_apart(points: numpy.ndarray, others: numpy.ndarray) -> float:
    # How far the point is that lies farthest from all the others.
    return max(numpy.linalg.norm(others - point, axis=1).min() for point in points)


@EACH
def test_ringed_forms_closes_rows_round_a_form(profile, kind, radius):
    shape, mesh = sheet(profile)
    form = form_on(shape, kind, radius)

    after = ringed_forms(shape, mesh, forms_of(shape, form))

    assert closed_rows_round(mesh, form.middle) == 0
    assert closed_rows_round(after, form.middle) >= 1
    assert faults(after) == faults(mesh)


@EACH
def test_ringed_forms_leaves_what_lies_far_away(profile, kind, radius):
    shape, mesh = sheet(profile)
    form = form_on(shape, kind, radius)

    after = ringed_forms(shape, mesh, forms_of(shape, form))

    far = numpy.linalg.norm(mesh.points - form.middle, axis=1) > 14 * QUAD
    assert set(map(tuple, mesh.points[far])) <= set(map(tuple, after.points))


def test_ringed_forms_without_a_form_gives_back_the_mesh():
    shape, mesh = sheet(boss)

    assert ringed_forms(shape, mesh, forms_of(shape)) is mesh


@pytest.mark.parametrize("kind", Kind)
def test_ringed_forms_without_room_for_rings_gives_back_the_mesh(kind):
    shape, mesh = sheet(boss)
    small = form_on(shape, kind, 0.5)

    assert ringed_forms(shape, mesh, forms_of(shape, small)) is mesh


def test_ringed_forms_lays_one_form_after_the_other():
    shape, mesh = sheet(numpy.zeros_like)
    found = [form_on(shape, Kind.SOFT, 3.5, at) for at in ((30, 30), (90, 90))]

    after = ringed_forms(shape, mesh, forms_of(shape, *found))

    assert [closed_rows_round(after, form.middle) >= 1 for form in found] == [True, True]


@EACH
def test_ringed_forms_gives_both_alike_sides_the_same(profile, kind, radius):
    shape, mesh = both_sides(*sheet(profile, ASIDE))
    form = form_on(shape, kind, radius, at=(MIDDLE + ASIDE, MIDDLE))

    after = ringed_forms(shape, mesh, forms_of(shape, form))

    assert closed_rows_round(after, form.middle) >= 1
    assert set(map(tuple, across(after.points, 0))) == set(map(tuple, after.points))
    assert faults(after) == faults(mesh)


@EACH
def test_ringed_forms_lays_the_other_side_by_itself_where_its_rows_differ(profile, kind, radius):
    shape, mesh = with_other_rows_across(profile, more=2)
    form = form_on(shape, kind, radius, at=(MIDDLE + ASIDE, MIDDLE))

    after = ringed_forms(shape, mesh, forms_of(shape, form))

    for middle in (form.middle, across(form.middle, 0)):
        assert closed_rows_round(after, middle) >= 1


@EACH
def test_ringed_forms_lays_neither_side_where_one_cannot_take_it(profile, kind, radius):
    shape, mesh = both_sides(*sheet(profile, ASIDE))
    mesh = without_quads(mesh, (-MIDDLE - ASIDE, MIDDLE), 4)
    form = form_on(shape, kind, radius, at=(MIDDLE + ASIDE, MIDDLE))

    assert ringed_forms(shape, mesh, forms_of(shape, form)) is mesh


def test_ringed_forms_lays_neither_side_where_one_has_room_for_a_single_ring():
    shape, mesh = with_other_rows_across(knob, more=3)
    form = form_on(shape, Kind.BUSY, 3, at=(MIDDLE + ASIDE, MIDDLE))

    assert ringed_forms(shape, mesh, forms_of(shape, form)) is mesh


def test_ringed_forms_in_the_middle_needs_the_same_quads_on_both_sides():
    shape, mesh = sheet(boss)
    mesh = without_quads(mesh, (MIDDLE + 8 * QUAD, MIDDLE), 1.5)
    form = form_on(shape, Kind.SOFT, 3.5, in_middle=True)

    assert ringed_forms(shape, mesh, Forms(QUAD, MIDDLE, [form])) is mesh


@EACH
def test_ringed_forms_in_the_middle_are_alike_on_both_sides_of_it(profile, kind, radius):
    # The plane between the sides does not go through the origin.
    shape, mesh = sheet(profile)
    form = form_on(shape, kind, radius, in_middle=True)

    after = ringed_forms(shape, mesh, Forms(QUAD, MIDDLE, [form]))

    assert closed_rows_round(after, form.middle) >= 1
    # The triangles of the sheet themselves are not alike.
    assert farthest_apart(across(after.points, MIDDLE), after.points) < 0.25 * QUAD


@pytest.mark.parametrize("kind", Kind)
def test_ringed_forms_beside_an_open_border_leaves_it_as_it_is(kind):
    shape, mesh = sheet(numpy.zeros_like)
    form = form_on(shape, kind, 3.5, at=(5.5 * QUAD, MIDDLE))

    after = ringed_forms(shape, mesh, forms_of(shape, form))

    before, now = (
        set(map(tuple, own.points[numpy.unique(open_edges(own))])) for own in (mesh, after)
    )
    assert before == now
    assert after is not mesh


@EACH
def test_ringed_forms_leaves_a_form_where_the_mesh_would_get_worse(
    profile, kind, radius, monkeypatch
):
    shape, mesh = sheet(profile)

    def torn(mesh, *_):
        return Relaid(QuadMesh(mesh.points, numpy.delete(mesh.quads, 820, axis=0)), [820])

    monkeypatch.setattr(rings, "rings_round_swell", torn)
    monkeypatch.setattr(rings, "rings_round_busy", torn)

    form = form_on(shape, kind, radius)

    assert ringed_forms(shape, mesh, forms_of(shape, form)) is mesh


def test_ringed_forms_gives_the_same_twice():
    shape, mesh = sheet(boss)
    found = forms_of(shape, form_on(shape, Kind.SOFT, 3.5))

    first, second = (ringed_forms(shape, mesh, found) for _ in range(2))

    assert (first.points == second.points).all()
    assert (first.quads == second.quads).all()


def test_ringed_forms_makes_only_few_irregular_points():
    shape, mesh = sheet(boss)

    after = ringed_forms(shape, mesh, forms_of(shape, form_on(shape, Kind.SOFT, 3.5)))

    edges, uses = edge_uses(after.quads)
    inside = numpy.setdiff1d(numpy.arange(len(after.points)), edges[uses == 1])
    # The four corners of the opening and the four of the field.
    assert (valence(after)[inside] != 4).sum() == 8


def test_soft_forms_knows_how_long_a_quad_is():
    points, triangles = raised(boss)

    found = soft_forms(surface_of((points, triangles)), (SIDE // int(QUAD)) ** 2)

    assert found.quad == pytest.approx(QUAD, rel=0.05)
    assert found.mirror is None
    assert [form.kind for form in found.found] == [Kind.SOFT]


def test_soft_forms_takes_the_mirror_of_the_surface():
    surface = surface_of(raised(boss), mirror=Plane(0, MIDDLE - QUAD))

    found = soft_forms(surface, (SIDE // int(QUAD)) ** 2)

    assert found.mirror == MIDDLE - QUAD
    assert [form.in_middle for form in found.found] == [True]


def test_ringed_forms_is_not_put_off_by_a_quad_without_a_side():
    shape, mesh = sheet(boss)
    beside = int(numpy.linalg.norm(mesh.points - [MIDDLE + 4 * QUAD, MIDDLE, 0], axis=1).argmin())
    points = mesh.points.copy()
    points[beside] = points[beside + 1]
    form = form_on(shape, Kind.SOFT, 3.5)

    after = ringed_forms(shape, QuadMesh(points, mesh.quads), forms_of(shape, form))

    assert closed_rows_round(after, form.middle) >= 1
