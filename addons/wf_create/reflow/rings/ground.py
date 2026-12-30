# The surface that rings are laid on, as each search wants it, and what laying them gives.
from dataclasses import dataclass
from functools import cached_property

import numpy

from ...services.surface_topology import Walls, triangle_tree
from ..guides.evened import EvenedShapes
from ..native import NearestPlaces
from ..quad_mesh import QuadMesh
from ..shape import Shape
from .forms import Forms

# In quads: bends smaller than this are gone from the calm surface.
_CALM = 0.35


class Ground:
    def __init__(self, shape: Shape, forms: Forms) -> None:
        # The length of a quad and the mirror are those that the forms were found with.
        self._shape, self.quad, self.mirror = shape, forms.quad, forms.mirror

    @cached_property
    def walls(self) -> Walls:
        return triangle_tree(self._shape.points, self._shape.triangles)

    @property
    def nearest(self) -> NearestPlaces:
        return self._shape.nearest

    @cached_property
    def calm(self) -> NearestPlaces:
        # The same surface without its small bends: rows find their way on it.
        points, triangles = self._shape.points, self._shape.triangles
        evened = EvenedShapes(points, triangles, self.quad, [_CALM])
        return NearestPlaces(evened.at(_CALM), triangles)

    def mirrored(self, places: numpy.ndarray) -> numpy.ndarray:
        return places * [-1, 1, 1] + [2 * self.mirror, 0, 0]


@dataclass(frozen=True)
class Relaid:
    # The points of the mesh before come first and its quads that stay too, then the new ones.
    mesh: QuadMesh
    # Which quads went, in rising order.
    replaced: numpy.ndarray


def tidy(mesh: QuadMesh) -> QuadMesh:
    # Only the points that a quad uses.
    used, quads = numpy.unique(mesh.quads, return_inverse=True)
    return QuadMesh(mesh.points[used], quads.reshape(-1, 4))
