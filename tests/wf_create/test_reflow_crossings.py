import math

import numpy
import pytest
from quad_doubles import needs_engine
from reflow_sleeves import neck
from reflow_tubes import RADIUS, bottle, ring_at, shape_of

from wf_create.reflow.limbs.crossings import lines_across, sharp_lines_across
from wf_create.reflow.limbs.skin import Skin
from wf_create.services.polylines import Line

pytestmark = [pytest.mark.blender, needs_engine]


def line_along() -> Line:
    height = numpy.linspace(5, 20, 40)
    return Line(numpy.stack((numpy.full(40, RADIUS), numpy.zeros(40), height), axis=1), False)


@pytest.mark.parametrize(("line", "steepness"), [(ring_at(12.0), 0), (line_along(), 1)])
def test_lines_across_tell_whether_a_line_goes_round_or_along(line, steepness):
    places = lines_across(neck().chart, [line], 1.0)

    assert places.steepness == pytest.approx(steepness, abs=0.1)


def test_lines_across_measure_a_line_in_quads():
    places = lines_across(neck().chart, [ring_at(12.0)], 1.0)

    assert places.lengths.sum() == pytest.approx(math.tau * RADIUS, rel=0.05)


def test_lines_across_far_from_the_limb_are_none():
    assert len(lines_across(neck().chart, [ring_at(100.0)], 1.0).along) == 0


def test_sharp_lines_across_a_smooth_wall_count_for_little():
    skin = Skin(shape_of(bottle()))

    places = sharp_lines_across(neck().chart, [ring_at(12.0)], 1.0, skin, 27.0)

    assert places.lengths.sum() == pytest.approx(0.02 * math.tau * RADIUS, rel=0.05)
