import numpy
import pytest
from quad_doubles import needs_engine
from reflow_tubes import COLUMNS, RADIUS, capsule, ring_at, shape_of

from wf_create.reflow.rows.followed import followed, on_both_sides
from wf_create.reflow.rows.guide_places import evenly, spaced
from wf_create.reflow.rows.twins import twins_of
from wf_create.services.polylines import Line

pytestmark = [pytest.mark.blender, needs_engine]

STRAIGHT = Line(numpy.array([[0.0, 0, 0], [1, 0, 0], [4, 0, 0]]), False)


def upright(angle: float, low: float, high: float) -> Line:
    way = RADIUS * numpy.array([numpy.cos(angle), numpy.sin(angle), 0])
    return Line(way + numpy.outer(numpy.linspace(low, high, 30), [0, 0, 1]), False)


@pytest.mark.parametrize("places_of", [spaced, evenly])
def test_places_are_even_and_reach_both_ends(places_of):
    places = places_of(STRAIGHT, 0.3)

    steps = numpy.diff(places.points[:, 0])
    assert steps == pytest.approx(steps[0])
    assert steps[0] <= 0.3
    assert places.points[[0, -1], 0].tolist() == [0, 4]
    assert places.ways == pytest.approx(numpy.tile([1, 0, 0], (len(places.ways), 1)))


def test_spaced_closed_line_runs_on_over_its_first_place():
    places = spaced(ring_at(6), 0.5)

    assert places.ways[0].tolist() == places.ways[-1].tolist()
    assert places.ways[0] == pytest.approx([0, 1, 0], abs=0.01)


def test_followed_without_guides_is_empty():
    mesh = capsule()

    found = followed(shape_of(mesh), mesh, 1.0)

    assert found.edges.shape == (0, 2)
    assert found.on == {}


def test_followed_ring_takes_the_whole_row_next_to_it():
    mesh = capsule()

    found = followed(shape_of(mesh, (ring_at(6.3),)), mesh, 1.0)

    assert len(found.edges) == COLUMNS
    assert set(mesh.points[found.edges][:, :, 2].ravel()) == {6}


def test_followed_two_rings_never_share_a_row():
    mesh = capsule()

    found = followed(shape_of(mesh, (ring_at(6.1), ring_at(6.4))), mesh, 1.0)

    assert all(len(guides) == 1 for guides in found.on.values())


def test_followed_far_guide_takes_nothing():
    mesh = capsule()

    found = followed(shape_of(mesh, (ring_at(6, radius=2 * RADIUS),)), mesh, 1.0)

    assert found.on == {}


def test_on_both_sides_gives_the_twin_row_the_twin_guide():
    mesh = capsule()
    guides = upright(0.02, 5, 15), upright(numpy.pi - 0.02, 5, 15)
    shape = shape_of(mesh, guides, mirror=0.0)
    found = followed(shape, mesh, 1.0)
    one_side = {vertex: on for vertex, on in found.on.items() if on == [0]}
    alone = type(found)(found.guides, one_side, found.edges)

    both = on_both_sides(alone, shape, mesh, twins_of(mesh, shape, 1.0).vertices, 1.0)

    assert both.on == found.on
