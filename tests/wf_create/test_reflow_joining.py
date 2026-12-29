import numpy
import pytest
from reflow_shapes import straight

from wf_create.reflow.guides.joining import Corner, joined
from wf_create.services.polylines import Line

pytestmark = pytest.mark.blender


def corner(start: float, end: float, y: float = 0.0, bend: float = 30.0) -> Corner:
    return Corner(straight((start, y, 0), (end, y, 0), 12), bend)


@pytest.mark.parametrize("turned", [False, True])
def test_joined_leads_one_line_on_in_the_other(turned: bool):
    second = corner(14, 11, bend=60) if turned else corner(11, 14, bend=60)

    (line,) = joined([corner(0, 10), second], 2.0)

    along = line.line.points[:, 0].tolist()
    assert along in (sorted(along), sorted(along, reverse=True))
    assert len(along) == 24
    assert line.bend == 45


def test_joined_takes_the_nearest_ends_first():
    lines = joined([corner(0, 10), corner(11.5, 20), corner(11, 14, y=0.2)], 2.0)

    assert sorted(len(line.line.points) for line in lines) == [12, 24]
    whole = max(lines, key=lambda line: len(line.line.points))
    assert numpy.unique(whole.line.points[:, 1]).tolist() == [0, 0.2]


def test_joined_leaves_far_and_closed_lines_alone():
    ring = Corner(Line(straight((11, 0, 0), (14, 0, 0)).points, True), 30.0)

    assert len(joined([corner(0, 10), corner(13, 20), ring], 2.0)) == 3


def test_joined_leaves_ends_apart_that_do_not_face_each_other():
    aside = Corner(straight((10.5, 0, 0), (10.5, 9, 0), 12), 30.0)

    assert len(joined([corner(0, 10), aside], 2.0)) == 2


def test_joined_nothing_is_nothing():
    assert joined([], 1.0) == []
