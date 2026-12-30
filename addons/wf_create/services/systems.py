# Many small systems of equations at once.
import numpy


def solved(
    systems: numpy.ndarray, right_sides: numpy.ndarray, near: numpy.ndarray | float = 0.0
) -> numpy.ndarray:
    # A triangle as thin as a needle can leave a system with no single answer. It gets the one that
    # is nearest to `near`.
    try:
        return numpy.linalg.solve(systems, right_sides)
    except numpy.linalg.LinAlgError:
        there = numpy.broadcast_to(near, right_sides.shape)
        way = numpy.linalg.pinv(systems, hermitian=True) @ (right_sides - systems @ there)
        return there + way
