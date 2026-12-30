import numpy
import pytest

from wf_create.core.mirror import Plane
from wf_create.services.polylines import Line
from wf_create.services.surface_widths import Widths

pytestmark = pytest.mark.blender


def upright(x: float) -> Line:
    y = numpy.linspace(0, 10, 11)
    return Line(numpy.stack((numpy.full(11, x), y, numpy.zeros(11)), axis=1))


def test_widths_grow_away_from_a_line_up_to_the_widest():
    widths = Widths.beside([upright(0)], [])

    wide, ways = widths.at(numpy.array([(0.0, 5, 0), (1, 5, 0), (2, 5, 0), (50, 5, 0)]))

    assert wide == pytest.approx([0.3, 0.5, 0.7, 1.8], abs=1e-6)
    assert numpy.abs(ways) == pytest.approx(numpy.tile((0, 1, 0), (4, 1)))


def test_widths_are_thin_beside_the_line_of_the_other_side_too():
    widths = Widths.beside([upright(3)], [Plane(0, 0.0)])

    wide, _ = widths.at(numpy.array([(-3.0, 5, 0), (0, 5, 0)]))

    assert wide == pytest.approx([0.3, 0.9], abs=1e-6)


def test_widths_of_a_mirror_that_is_not_in_the_middle_are_thin_on_its_other_side():
    widths = Widths.beside([upright(3)], [Plane(0, 5.0)])

    wide, _ = widths.at(numpy.array([(7.0, 5, 0), (-3, 5, 0)]))

    assert wide == pytest.approx([0.3, 1.5], abs=1e-6)


def test_widths_without_lines_are_left_to_the_shape():
    assert Widths.beside([], [Plane(0, 0.0)]) is None
