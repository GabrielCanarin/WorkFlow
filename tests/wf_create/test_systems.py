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
