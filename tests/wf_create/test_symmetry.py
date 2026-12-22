import numpy
import pytest
from surface_shapes import flat, ring

from wf_create.services.symmetry import matches

pytestmark = pytest.mark.blender

ORIGIN = (0.0, 0.0, 0.0)


def unit_ring() -> tuple[numpy.ndarray, numpy.ndarray]:
    whole = ring()
    return whole.points / numpy.ptp(whole.points, axis=0).max(), whole.triangles


def test_matches_of_a_ring_are_whole_on_every_axis():
    found = matches(*unit_ring(), ORIGIN)

    assert [match.share for match in found] == pytest.approx([1, 1, 1], abs=0.01)
    assert [match.place for match in found] == [0, 0, 0]


def test_matches_finds_the_middle_when_the_origin_is_elsewhere():
    points, triangles = unit_ring()

    found = matches(points + numpy.array((0.2, 0, 0)), triangles, ORIGIN)

    assert found[0].place == pytest.approx(0.2, abs=1e-3)
    assert found[0].share > 0.98


def test_matches_finds_the_middle_of_a_shape_with_a_bump_on_one_side():
    # The box around it is 5 % longer on one side.
    points, triangles = unit_ring()
    points = points.copy()
    points[points[:, 0].argmax(), 0] += 0.05

    match = matches(points, triangles, (5.0, 0, 0))[0]

    assert match.place == pytest.approx(0, abs=2e-3)
    assert 0.95 < match.share < 1


def test_matches_of_a_shape_without_two_equal_sides_are_low():
    points, triangles = unit_ring()
    wedge = points * (1, 1, 1)
    wedge[:, 2] *= 0.2 + numpy.maximum(points[:, 0], 0) * 4

    assert matches(wedge, triangles, ORIGIN)[0].share < 0.8


def test_matches_across_a_flat_sheet_are_none():
    points, triangles = flat(10, 10)

    found = matches(points / 10, triangles, ORIGIN)

    assert found[0].share > 0.98
    assert found[2].share == 0
