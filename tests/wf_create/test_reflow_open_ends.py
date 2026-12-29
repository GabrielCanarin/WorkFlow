import numpy
import pytest

from wf_create.reflow.guides.open_ends import Meeting, OpenEnds, run_together

pytestmark = pytest.mark.blender

MEETING = Meeting(gap=2.0, facing=0.7, ahead=0.6, touching=0.2)


def straight(start: float, end: float) -> numpy.ndarray:
    return numpy.linspace((start, 0, 0), (end, 0, 0), 12)


def open_ends(*lines: numpy.ndarray) -> OpenEnds:
    ends = OpenEnds(len(lines), MEETING)
    for number, line in enumerate(lines):
        ends.add(number, line)
    return ends


def test_next_pair_gives_the_nearest_ends_first():
    ends = open_ends(straight(0, 10), straight(11.5, 20), straight(21, 30))

    assert ends.next_pair() == (3, 4)
    assert ends.next_pair() is None


def test_next_pair_never_joins_a_line_to_itself():
    turns = numpy.linspace(0, 1.95 * numpy.pi, 60)
    ring = 2 * numpy.stack((numpy.cos(turns), numpy.sin(turns), 0 * turns), axis=1)

    assert open_ends(ring).next_pair() is None


def test_next_pair_forgets_the_line_that_had_the_number_before():
    ends = open_ends(straight(0, 10), straight(11, 20), straight(21.5, 30))
    first = ends.next_pair()

    ends.add(0, straight(0, 20))

    assert first == (1, 2)
    assert ends.next_pair() == (1, 4)
    assert ends.next_pair() is None


def test_run_together_leads_from_the_ends_that_meet():
    first, second = numpy.arange(3), numpy.arange(10, 13)

    assert run_together(first, second, (1, 2)).tolist() == [0, 1, 2, 10, 11, 12]
    assert run_together(first, second, (0, 3)).tolist() == [2, 1, 0, 12, 11, 10]
