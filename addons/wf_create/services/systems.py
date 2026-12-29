# Many small systems of equations at once.
import numpy


def solved(systems: numpy.ndarray, right_sides: numpy.ndarray) -> numpy.ndarray:
    # A triangle as thin as a needle can leave a system with no single answer. It gets the smallest.
    try:
        return numpy.linalg.solve(systems, right_sides)
    except numpy.linalg.LinAlgError:
        return numpy.linalg.pinv(systems, hermitian=True) @ right_sides
