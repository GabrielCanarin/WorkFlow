import numpy
import pytest
from reflow_shapes import straight

from wf_create.reflow.guides.taken import Taken

pytestmark = pytest.mark.blender


def test_taken_leaves_everything_free_while_it_is_empty():
    assert Taken().free(numpy.zeros((3, 3)), 5.0).all()


def test_taken_knows_every_line_it_was_given():
    lines = [straight((x, 0, 0), (x, 9, 0), count) for x, count in ((0, 30), (10, 5), (20, 40))]
    taken = Taken(lines=[lines[0].points])
    for line in lines[1:]:
        taken.add(line.points)

    free = taken.free(numpy.array([[x, 0, 0] for x in (1, 5, 11, 19, 25)], dtype=float), 2.0)

    assert free.tolist() == [False, True, False, False, True]
