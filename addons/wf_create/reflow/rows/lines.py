# Puts a row of quads on every guide that has none, by small rebuilds round each stretch that was
# lost. What the rebuilds are worth is judged round them only.
import ctypes
import weakref
from itertools import pairwise

import numpy

from ...services.polylines import Line
from ...services.surface_grid import Grid
from ..mates import mates
from ..native import LIBRARY, THREADS, address, as_doubles, as_indices, folded_points
from ..quad_mesh import QuadMesh, median_edge
from ..shape import Shape
from .guide_places import GuidePlaces, evenly
from .made_mesh import taken, without_loose
from .mended import mended
from .plates import plates_apart
from .walls import Walls

_PASSES = 3
# In quads: the step between the places of a guide, and the shortest guide that gets a row.
_STEP, _SHORTEST = 0.2, 1.5
# In quads: how far from a stretch the quads are laid again, tried one after the other.
_RADII = (0.9, 1.5, 2.2, 3.6)
# Quads that stand more aslant than this lose their guide, from 0 to 1.
_ASLANT = 0.2
# In quads: how long the pieces are that a lost stretch is cut into, and how far beyond both ends
# the quads belong to it.
_PIECE, _BEYOND = 5, 0.8
# So many places of the shape are enough to see that none of them loses its quads.
_MOST_PLACES = 80_000


def with_lines(shape: Shape, mesh: QuadMesh) -> QuadMesh:
    quad = median_edge(mesh)
    guides = [line for line in shape.guides if _length(line) >= _SHORTEST * quad]
    if not guides:
        return mesh
    lines = _Lines(shape, guides, without_loose(mesh), quad)
    for _ in range(_PASSES):
        if not lines.rebuilt():
            break
    laid, twins = lines.mesh()
    points = Walls(laid.quads).kept(laid.points, plates_apart(laid), twins)
    apart = mended(QuadMesh(points, laid.quads), shape.walls, quad)
    return laid if (folded_points(apart) & ~folded_points(laid)).any() else apart


def _length(line: Line) -> float:
    return float(numpy.linalg.norm(numpy.diff(line.points, axis=0), axis=1).sum())


class _Lines:
    # A mesh that the library changes bit by bit.
    def __init__(self, shape: Shape, guides: list[Line], mesh: QuadMesh, quad: float) -> None:
        self._quad, self._step = quad, _STEP * quad
        places = [evenly(line, self._step) for line in guides]
        counts = [len(guide.points) for guide in places]
        self._begins = as_indices(numpy.concatenate(([0], numpy.cumsum(counts))))
        self._guide_of = numpy.repeat(numpy.arange(len(guides)), counts)
        self._lines = ctypes.c_void_p(
            LIBRARY.lines_new(
                self._world(shape, places),
                *_mesh_given(shape, mesh, quad),
                *_shape_given(shape),
                len(guides),
                address(self._begins),
                address(numpy.array([line.closed for line in guides], dtype=numpy.int8)),
            )
        )
        weakref.finalize(self, LIBRARY.lines_free, self._lines)

    def rebuilt(self) -> bool:
        # One pass over all that is lost. False when nothing was laid.
        stretches = as_indices(self._lost_stretches()).reshape(-1, 5)
        radii = as_doubles(_RADII)
        given = len(stretches), address(stretches), len(radii), address(radii)
        return LIBRARY.lines_pass(self._lines, *given, THREADS) > 0

    def mesh(self) -> tuple[QuadMesh, numpy.ndarray]:
        # And the mate of each vertex.
        mesh = taken(LIBRARY.lines_mesh(self._lines))
        twins = numpy.empty(len(mesh.points), dtype=numpy.int32)
        LIBRARY.lines_mates(self._lines, address(twins))
        return mesh, twins

    def _world(self, shape: Shape, places: list[GuidePlaces]) -> ctypes.c_void_p:
        points, triangles = as_doubles(shape.points), as_indices(shape.triangles)
        return ctypes.c_void_p(
            LIBRARY.line_world_new(
                address(points),
                len(triangles),
                address(triangles),
                len(self._guide_of),
                address(as_doubles(numpy.concatenate([guide.points for guide in places]))),
                address(as_doubles(numpy.concatenate([guide.ways for guide in places]))),
                address(as_indices(self._guide_of)),
                ctypes.c_double(self._quad),
                ctypes.c_double(self._step),
            )
        )

    def _lost_stretches(self) -> list[tuple[int, int, int, int, int]]:
        # Where no edge lies on a guide or the quads stand aslant to it, the worst first: the first
        # and the last place, the same with what lies beyond, and the guide.
        count = len(self._guide_of)
        on, slant = numpy.zeros(count, dtype=numpy.int8), numpy.zeros(count)
        LIBRARY.lines_cover(self._lines, address(on), address(slant), THREADS)
        lost = on == 0
        bad = numpy.concatenate(([False], lost | (slant > _ASLANT), [False]))
        guide_of = numpy.concatenate(([-1], self._guide_of, [-1]))
        begins = bad[1:-1] & (~bad[:-2] | (guide_of[:-2] != guide_of[1:-1]))
        ends = bad[1:-1] & (~bad[2:] | (guide_of[2:] != guide_of[1:-1]))
        beyond = int(_BEYOND * self._quad / self._step)
        stretches = []
        for begin, end in zip(numpy.flatnonzero(begins), numpy.flatnonzero(ends) + 1, strict=True):
            pieces = max(1, round((end - begin) * self._step / self._quad / _PIECE))
            cuts = numpy.linspace(begin, end, pieces + 1).astype(int)
            for first, after in pairwise(cuts.tolist()):
                guide = int(self._guide_of[first])
                least, most = int(self._begins[guide]), int(self._begins[guide + 1]) - 1
                wider = max(first - beyond, least), min(after - 1 + beyond, most)
                worth = float(lost[first:after].sum() + slant[first:after].sum())
                stretches.append((worth, (first, after - 1, *wider, guide)))
        return [stretch for _, stretch in sorted(stretches, key=lambda one: -one[0])]


def _mesh_given(shape: Shape, mesh: QuadMesh, quad: float) -> tuple[object, ...]:
    points, quads = as_doubles(mesh.points), as_indices(mesh.quads)
    border = Grid.of(mesh.quads, len(points)).border.astype(numpy.int8)
    arrays = map(address, (quads, as_indices(mates(mesh, shape, quad)), border))
    mirror = ctypes.c_double(shape.mirror or 0)
    return len(points), address(points), len(quads), *arrays, mirror


def _shape_given(shape: Shape) -> tuple[int, ctypes.c_void_p]:
    places = as_doubles(shape.points[:: max(1, len(shape.points) // _MOST_PLACES)])
    return len(places), address(places)
