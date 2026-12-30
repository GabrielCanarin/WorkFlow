import numpy
import pytest
from quad_doubles import needs_engine
from reflow_posts import is_sound
from reflow_wires import quad_ball

from wf_create.reflow.tubes.patched import patched
from wf_create.reflow.tubes.sheet import Sheet

pytestmark = [pytest.mark.blender, needs_engine]


def test_patched_turns_new_quads_like_the_old_ones():
    ball, taken = quad_ball(), numpy.arange(10)

    after = patched(Sheet(ball), taken, ball.points, ball.quads[taken][:, ::-1])

    assert is_sound(after.mesh)


def test_patched_drops_the_vertices_nothing_has_any_more():
    ball, first = quad_ball(), 9
    around = numpy.flatnonzero((ball.quads == ball.quads[first, 0]).any(axis=1))
    middle = ball.points[ball.quads[first, 0]][None]
    quads = ball.quads[around].copy()
    quads[quads == ball.quads[first, 0]] = len(ball.points)

    after = patched(Sheet(ball), around, numpy.concatenate((ball.points, middle)), quads)

    assert len(after.mesh.points) == len(ball.points)
    assert after.before[-1] == len(ball.points)


def test_patched_refuses_quads_that_leave_a_hole():
    ball = quad_ball()

    after = patched(Sheet(ball), numpy.arange(10), ball.points, ball.quads[:9])

    assert after is None
