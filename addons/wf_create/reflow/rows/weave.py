# The quads round irregular vertices woven again inside the same outline, so that they meet in fewer
# of them: the same steps as services/surface_reweave.py, done by the library.
import ctypes
import weakref

import numpy

from ..native import LIBRARY, address, as_doubles, as_indices
from ..quad_mesh import QuadMesh
from .made_mesh import taken


class Weave:
    def __init__(self, points: numpy.ndarray, triangles: numpy.ndarray, quad: float) -> None:
        self._quad = quad
        points, triangles = as_doubles(points / quad), as_indices(triangles)
        self.shape = ctypes.c_void_p(
            LIBRARY.weave_shape_new(address(points), len(triangles), address(triangles))
        )
        weakref.finalize(self, LIBRARY.weave_shape_free, self.shape)

    def __call__(self, mesh: QuadMesh, barred: numpy.ndarray, largest: int) -> QuadMesh:
        # `barred`: the quads that stay. `largest`: the most quads that are replaced at once.
        points, quads = as_doubles(mesh.points / self._quad), as_indices(mesh.quads)
        given = map(address, (quads, barred.astype(numpy.int8)))
        made = LIBRARY.woven_mesh(
            self.shape, len(points), address(points), len(quads), *given, largest
        )
        woven = taken(made)
        return QuadMesh(woven.points * self._quad, woven.quads)


def longest_row(quads: numpy.ndarray) -> float:
    # The edges of the longest row of quads, for each quad of the mesh.
    return LIBRARY.longest_row(len(quads), address(as_indices(quads))) / len(quads)
