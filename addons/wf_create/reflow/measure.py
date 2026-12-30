# What is measured on a surface before anything lies on it.
import numpy

from ..services.surface_topology import face_normals


def quad_side(points: numpy.ndarray, triangles: numpy.ndarray, count: int) -> float:
    # Of each of so many quads over the whole surface.
    return (face_normals(points, triangles)[1].sum() / count) ** 0.5
