from dataclasses import replace

import numpy
import pytest
import surface_shapes as shapes

from wf_create.core.mirror import Plane
from wf_create.services.cut_carried import carried
from wf_create.services.cut_sides import Cut
from wf_create.services.polylines import Line, above_mirror, tangents
from wf_create.services.sections import Divided
from wf_create.services.surface_mirror import with_other_sides

pytestmark = pytest.mark.blender

# A sheet of cloth twelve units wide, closed all around and much thinner than a quad.
WIDE, THICK = 12, 0.2
COUNT = 288
# The place of a hole in the middle of it.
LOW, HIGH = 5.0, 7.0


def sheet(hole: int = 0) -> tuple[numpy.ndarray, numpy.ndarray]:
    # With as many triangles to a quad as a mended one has.
    block = shapes.block_with_hole(hole)
    points, triangles = block.points, block.triangles
    for _ in range(3):
        points, triangles = shapes.finer(points, triangles)
    return points * (1, 1, THICK), triangles


def through(place: float, start: float, end: float, axis: int = 0) -> Line:
    # Once around the cloth between two places across it.
    steps = numpy.linspace(start, end, 40)
    under, over = numpy.zeros_like(steps), numpy.full_like(steps, THICK)
    across = numpy.concatenate((steps, steps[::-1], steps[:1]))
    points = numpy.zeros((len(across), 3))
    points[:, axis], points[:, 1 - axis] = place, across
    points[:, 2] = numpy.concatenate((under, over, under[:1]))
    return Line(points, True)


def beside_the_hole(place: float, axis: int = 0) -> list[Cut]:
    return [Cut(through(place, 0, LOW, axis)), Cut(through(place, HIGH, WIDE, axis))]


def test_carried_makes_one_cut_of_the_ones_on_both_sides_of_a_tear():
    (cut,) = carried(beside_the_hole(6.1), sheet(2), sheet(), None, COUNT)

    assert cut.line.closed
    assert cut.line.length == pytest.approx(2 * WIDE, rel=0.05)
    assert cut.line.points[:, 0] == pytest.approx(6.1, abs=0.2)
    assert len(Divided.of(*sheet(), [cut], None, COUNT).sections) == 2


def test_carried_of_cuts_that_cross_each_other_are_both_whole():
    cuts = [Cut(through(3.1, 0, WIDE)), *beside_the_hole(6.1, axis=1)]

    found = carried(cuts, sheet(2), sheet(), None, COUNT)

    assert [cut.line.closed for cut in found] == [True, True]
    assert [cut.line.length for cut in found] == pytest.approx([2 * WIDE] * 2, rel=0.05)
    assert len(Divided.of(*sheet(), found, None, COUNT).sections) == 4


def test_carried_makes_one_cut_of_the_ones_through_shreds_that_hang_loose():
    points, triangles = sheet()
    shreds = [points * (1, 0.3, 1) + (0, place, 0) for place in (0.0, 4.2, 8.4)]
    torn = (
        numpy.concatenate(shreds),
        numpy.concatenate([triangles + len(points) * at for at in range(3)]),
    )
    cuts = [Cut(through(6.1, place, place + 3.6)) for place in (0.0, 4.2, 8.4)]

    (cut,) = carried(cuts, torn, sheet(), None, COUNT)

    assert cut.line.points[:, 0] == pytest.approx(6.1, abs=0.2)
    assert len(Divided.of(*sheet(), [cut], None, COUNT).sections) == 2


def test_carried_goes_straight_on_where_a_shred_hangs_over_the_cut():
    points, triangles = sheet(2)
    shred, own = sheet()
    shred = shred * (0.15, 0.13, 1) + (5.0, 5.2, 0)
    torn = numpy.concatenate((points, shred)), numpy.concatenate((triangles, own + len(points)))

    (cut,) = carried(beside_the_hole(6.1), torn, sheet(), None, COUNT)

    assert cut.line.points[:, 0] == pytest.approx(6.1, abs=0.2)


def test_carried_is_on_the_kept_side_of_the_mirror_and_what_the_cut_was():
    mirror = Plane(0, 8.0, side=-1)
    torn, mended = (with_other_sides(*mesh, [mirror]) for mesh in (sheet(2), sheet()))
    cuts = [replace(cut, alone=True, around=True) for cut in beside_the_hole(6.1)]

    (cut,) = carried(cuts, torn, mended, mirror, COUNT)

    assert (cut.alone, cut.around, cut.behind) == (True, True, False)
    assert above_mirror(cut.line.points, mirror).min() > 1.5


@pytest.mark.parametrize("turned", [False, True])
def test_carried_has_on_its_left_what_the_cut_had_there(turned):
    lines = [cut.line for cut in beside_the_hole(6.1)]
    cuts = [Cut(Line(line.points[::-1] if turned else line.points, True)) for line in lines]

    (cut,) = carried(cuts, sheet(2), sheet(), None, COUNT)

    over = cut.line.points[:, 2] > THICK / 2
    assert numpy.sign(tangents(cut.line)[over, 1].sum()) == (1 if turned else -1)
