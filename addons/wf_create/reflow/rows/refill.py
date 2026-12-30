# Fewer irregular vertices, or quieter ones: the quads round them are laid again inside the same
# outline. Rows on a guide stay, and both sides get the same edit.
import ctypes
import weakref

import numpy

from ...services.surface_grid import Grid
from ..mates import mates
from ..native import LIBRARY, THREADS, address, as_doubles, as_indices
from ..quad_mesh import QuadMesh, median_edge, unique_pairs
from ..shape import Shape
from .followed import followed
from .guide_places import spaced
from .made_mesh import taken, without_loose
from .mended import mended

# In quads: the step between the places of a guide.
_STEP = 0.35
# A corner of a guide: it turns more than so many degrees within a few places before and after.
_CORNER, _BESIDE = 40, 3
# In quads: a closed guide smaller than this is a hub, and irregular vertices belong inside.
_HUB = 8


def refilled(shape: Shape, mesh: QuadMesh) -> QuadMesh:
    mesh = without_loose(mesh)
    quad = median_edge(mesh)
    found = mates(mesh, shape, quad)
    held, edges = _held(shape, mesh, found, quad)
    given = as_doubles(mesh.points), as_indices(mesh.quads), as_indices(found), held
    points, quads, twins, held = map(address, given)
    surroundings = _Surroundings(shape, quad)
    made = LIBRARY.refilled_mesh(
        surroundings.handle,
        len(mesh.points),
        points,
        len(mesh.quads),
        quads,
        twins,
        held,
        len(edges),
        address(edges),
        THREADS,
    )
    return mended(taken(made), shape.walls, quad)


def _held(
    shape: Shape, mesh: QuadMesh, mates_: numpy.ndarray, quad: float
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The rows on guides, those on their other side and the seam: their vertices and their edges.
    edges = followed(shape, mesh, quad).edges
    there = mates_[edges]
    pairs = Grid.of(mesh.quads, len(mesh.points)).pairs
    seam = pairs[(mates_[pairs] == pairs).all(axis=1)]
    edges = unique_pairs(numpy.concatenate((edges, there[(there >= 0).all(axis=1)], seam)))
    count = len(mesh.points)
    real = numpy.isin(edges @ [count, 1], pairs @ [count, 1])
    edges = as_indices(edges[real])
    held = numpy.zeros(count, dtype=numpy.int8)
    held[edges] = 1
    return held, edges


class _Surroundings:
    # The shape and its guides, for the library.
    def __init__(self, shape: Shape, quad: float) -> None:
        points, triangles = as_doubles(shape.points), as_indices(shape.triangles)
        self.handle = ctypes.c_void_p(
            LIBRARY.refill_shape_new(
                address(points),
                len(triangles),
                address(triangles),
                ctypes.c_double(quad),
                ctypes.c_double(numpy.nan if shape.mirror is None else shape.mirror),
            )
        )
        weakref.finalize(self, LIBRARY.refill_shape_free, self.handle)
        guides = [spaced(line, _STEP * quad) for line in shape.guides]
        places = _joined([guide.points for guide in guides])
        ways = _joined([guide.ways for guide in guides])
        corners = _joined([guide.points[_turns(guide.ways)] for guide in guides])
        hubs = _hubs(shape, quad)
        LIBRARY.refill_set_guides(
            self.handle,
            len(places),
            address(places),
            address(ways),
            len(corners),
            address(corners),
            len(hubs),
            address(hubs),
        )


def _hubs(shape: Shape, quad: float) -> numpy.ndarray:
    # The middle and the radius of each small closed guide.
    hubs = []
    for line in shape.guides:
        middle = line.points.mean(axis=0)
        radius = numpy.linalg.norm(line.points - middle, axis=1).max()
        if line.closed and radius < _HUB * quad:
            hubs.append((*middle, radius))
    return as_doubles(numpy.array(hubs).reshape(-1, 4))


def _joined(places: list[numpy.ndarray]) -> numpy.ndarray:
    return as_doubles(numpy.concatenate((numpy.zeros((0, 3)), *places)))


def _turns(ways: numpy.ndarray) -> numpy.ndarray:
    place = numpy.arange(len(ways))
    before = ways[numpy.maximum(place - _BESIDE, 0)]
    after = ways[numpy.minimum(place + _BESIDE, len(ways) - 1)]
    return (before * after).sum(axis=1) < numpy.cos(numpy.radians(_CORNER))
