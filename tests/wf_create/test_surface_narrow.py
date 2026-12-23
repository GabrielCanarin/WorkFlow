import numpy
import pytest
from surface_shapes import cube, flat

from wf_create.services.polylines import Line
from wf_create.services.surface_narrow import Narrows
from wf_create.services.surface_topology import Surface

pytestmark = pytest.mark.blender

QUAD = 2.0


def along(place: float) -> Line:
    return Line(numpy.array([(place, 0.0, 0), (place, 20, 0)]))


def sheet() -> Surface:
    return Surface.of(*flat(20, 20))


def test_refined_puts_triangles_between_two_close_lines():
    surface = sheet()

    fine, places = Narrows([along(10), along(11)], QUAD, surface).refined(surface, surface.points)

    middle = fine.points[numpy.abs(fine.points[:, 0] - 10.5) < 0.3]
    assert len(middle) > 20
    assert places == pytest.approx(fine.points)
    assert fine.areas.sum() == pytest.approx(surface.areas.sum())
    # Far from there nothing changes.
    assert (fine.points[:, 0] < 5).sum() == (surface.points[:, 0] < 5).sum()


@pytest.mark.parametrize(
    "lines",
    [
        [],
        [along(10)],
        [along(5), along(15)],
        [along(10), Line(numpy.array([(0.0, 10, 0), (20, 10, 0)]))],
    ],
    ids=["none", "one", "far", "crossing"],
)
def test_refined_without_close_lines_leaves_the_surface_as_it_is(lines):
    surface = sheet()

    assert Narrows(lines, QUAD, surface).refined(surface, surface.points)[0] is surface


def test_refined_leaves_two_lines_on_the_faces_of_a_thin_sheet_apart():
    # They are close, but nothing lies between them.
    box = cube(20)
    thin = box.moved(box.points * (1, 1, 0.1))
    above, below = (Line(numpy.array([(0, -0.9, side), (0, 0.9, side)])) for side in (0.1, -0.1))

    assert Narrows([above, below], 0.3, thin).refined(thin, thin.points)[0] is thin


def test_nearness_fades_away_from_the_strip():
    points = numpy.array([(10.0, 10, 0), (13, 10, 0), (20, 10, 0)])

    between, beside, far = Narrows([along(10), along(11)], QUAD, sheet()).nearness(points)

    assert between == pytest.approx(1, abs=0.05)
    assert 0.2 < beside < 0.8
    assert far == 0


def test_nearness_without_close_lines_is_nothing():
    assert not Narrows([along(10)], QUAD, sheet()).nearness(sheet().points).any()
