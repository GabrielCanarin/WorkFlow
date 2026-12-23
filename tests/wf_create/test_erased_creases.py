import numpy
import pytest

from wf_create.core.mirror import Plane
from wf_create.services.erased_creases import are_erased, toggled
from wf_create.services.polylines import Line

pytestmark = pytest.mark.blender

QUAD = 0.1


def crease(start: float = 0.0, end: float = 1.0, height: float = 0.5) -> Line:
    return Line(numpy.array([(start, height, 0), (end, height, 0)]))


def test_are_erased_tells_a_crease_found_again_a_little_different():
    found = [crease(0.02, 0.9, 0.51), crease(height=0.55), crease(height=0.9)]

    # The second one is the other corner of a step, half a quad away.
    assert are_erased(found, [crease()], [], QUAD) == [True, False, False]


def test_are_erased_keeps_a_crease_of_which_only_a_piece_was_erased():
    assert are_erased([crease(0, 3)], [crease(0, 1)], [], QUAD) == [False]


def test_are_erased_looks_on_the_other_side_of_the_mirror():
    assert are_erased([crease(0.2, 1)], [crease(-1, -0.2)], [Plane(0, 0.0)], QUAD) == [True]


def test_toggled_erases_and_brings_back():
    other = crease(height=0.9)

    erased = toggled(crease(), [other], [], QUAD)
    assert are_erased([crease(), other], erased, [], QUAD) == [True, True]

    back = toggled(crease(), erased, [], QUAD)
    assert back == [other]


def test_toggled_brings_back_a_crease_erased_in_two_pieces():
    pieces = [crease(0, 0.4), crease(0.45, 1)]

    assert toggled(crease(), pieces, [], QUAD) == []
