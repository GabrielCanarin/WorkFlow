import numpy
import pytest

from wf_create.core.mirror import Plane
from wf_create.services.polylines import Line
from wf_create.services.surface_drawn import drawn_on_part, guides

pytestmark = pytest.mark.blender

QUAD = 0.1


def straight(start: tuple, end: tuple) -> Line:
    return Line(numpy.linspace(start, end, 40))


def test_drawn_on_part_cuts_a_line_exactly_at_the_mirror():
    (part,) = drawn_on_part([Line(numpy.array([[-0.2, 0, 0], [1.0, 0, 0]]))], [Plane(0, 0.0, 1)])[
        :1
    ]

    assert part.points[:, 0].min() == 0
    assert part.points[:, 0].max() == 1


def test_drawn_on_part_brings_over_a_line_of_the_side_that_is_not_made():
    parts = drawn_on_part([straight((-1, 0, 0), (-0.5, 1, 0))], [Plane(0, 0.0, 1)])

    assert len(parts) == 1
    assert parts[0].points[0] == pytest.approx((1, 0, 0))


def test_guides_without_a_drawing_are_the_creases():
    creases = [straight((0, 0, 0), (1, 0, 0))]

    assert guides([], creases, [], QUAD) == creases


def test_guides_put_a_drawn_line_on_the_corner_it_follows():
    corner = straight((0, 0, 0), (1, 0, 0))
    drawn = straight((0, 0.06, 0), (1, 0.06, 0))

    (guide,) = guides([drawn], [corner], [], QUAD)

    assert numpy.abs(guide.points[:, 1]).max() < 1e-6


def test_guides_keep_a_drawn_line_that_crosses_a_corner():
    corner = straight((0, 0, 0), (1, 0, 0))
    drawn = straight((0.5, -0.5, 0), (0.5, 0.5, 0))

    guide, crease = guides([drawn], [corner], [], QUAD)

    assert numpy.abs(guide.points[:, 0] - 0.5).max() < 1e-6
    assert crease.length == pytest.approx(1)


def test_guides_drop_a_line_drawn_twice():
    twice = [straight((0, 0, 0), (1, 0, 0)), straight((0, 0.03, 0), (1, 0.03, 0))]

    assert len(guides(twice, [], [], QUAD)) == 1


def test_guides_leave_the_mirror_itself_alone():
    drawn = straight((0.02, 0, 0), (0.02, 1, 0))

    assert guides([drawn], [], [Plane(0, 0.0, 1)], QUAD) == []
