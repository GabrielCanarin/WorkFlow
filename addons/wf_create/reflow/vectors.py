# Vectors by the row, for all that is measured on a mesh.
import numpy


def unit(vectors: numpy.ndarray) -> numpy.ndarray:
    return vectors / (numpy.linalg.norm(vectors, axis=-1, keepdims=True) + 1e-30)


def soft_unit(vectors: numpy.ndarray) -> numpy.ndarray:
    # One that has hardly any length comes out shorter: its way says nothing.
    return vectors / (numpy.linalg.norm(vectors, axis=-1, keepdims=True) + 1e-15)


def dots(first: numpy.ndarray, second: numpy.ndarray) -> numpy.ndarray:
    return (first * second).sum(axis=1)


def degrees_between(first: numpy.ndarray, second: numpy.ndarray) -> numpy.ndarray:
    # Of directions one long.
    return numpy.degrees(numpy.arccos(numpy.clip(dots(first, second), -1, 1)))
