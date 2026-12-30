import numpy
import pytest

from wf_create.services.systems import solved


def test_solved_gives_the_answer_of_every_system():
    systems = numpy.array([numpy.diag((1.0, 2, 4)), numpy.diag((2.0, 2, 2))])

    answers = solved(systems, numpy.ones((2, 3, 1)))

    assert answers[..., 0].tolist() == [[1, 0.5, 0.25], [0.5, 0.5, 0.5]]


def test_solved_with_one_system_without_an_answer_still_solves_the_others():
    # As a triangle of the curvature that is as thin as a needle leaves it.
    u, v = 1.0, 0.5
    needle = numpy.array([(u * u, u * v, 0), (u * v, u * u + v * v, u * v), (0, u * v, v * v)])
    systems = numpy.array([numpy.diag((1.0, 2, 4)), needle])

    answers = solved(systems, numpy.ones((2, 3, 1)))

    assert numpy.isfinite(answers).all()
    assert answers[0, :, 0] == pytest.approx((1, 0.5, 0.25))


def test_solved_gives_a_system_without_a_single_answer_the_one_nearest_to_a_place():
    # A plane: whatever is on it will do.
    plane = numpy.diag((0.0, 0, 1))
    near = numpy.array([(9.0, 9, 9), (7.0, 5, 3)])[..., None]
    right_sides = numpy.array([(1.0, 2, 4), (0, 0, 2)])[..., None]

    answers = solved(numpy.array([numpy.diag((1.0, 2, 4)), plane]), right_sides, near)

    assert answers[0, :, 0] == pytest.approx((1, 1, 1))
    assert answers[1, :, 0] == pytest.approx((7, 5, 2))
