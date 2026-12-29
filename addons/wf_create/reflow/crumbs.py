# Loose pieces of a few quads at most, like a screw: the engine takes hundreds of quads for one.
# Each becomes a small box, or a small grid where it is a sheet, that lies on it.
from collections.abc import Iterator

import numpy

from ..services.surface_fit import folded_vertices
from ..services.surface_topology import Surface, Walls, cross, unit
from .pieces import Pieces
from .quad_mesh import QuadMesh, put_together

# In quads: how long such a piece is at most, and how far from its quads it may be anywhere.
_LARGEST, _NEAR = 3.0, 0.4
_CORNERS = ((0, 0), (1, 0), (1, 1), (0, 1))


def crumbs_of(pieces: Pieces) -> tuple[numpy.ndarray, QuadMesh]:
    # The numbers of those pieces, and the quads of all of them.
    laid = dict(_laid(pieces))
    return numpy.array([*laid], dtype=numpy.int64), put_together([*laid.values()])


def _laid(pieces: Pieces) -> Iterator[tuple[int, QuadMesh]]:
    low, high = pieces.boxes
    small = (high - low).max(axis=1) < _LARGEST * pieces.quad
    for piece in numpy.flatnonzero(small & (pieces.areas > 0)).tolist():
        corners = pieces.corners[pieces.triangles_of[piece]]
        used, triangles = numpy.unique(corners, return_inverse=True)
        surface = Surface.of(pieces.places[used], triangles.reshape(-1, 3))
        mesh = _laid_on(surface, pieces.quad, closed=bool(pieces.closed[piece]))
        if mesh is not None:
            yield piece, mesh


def _laid_on(surface: Surface, quad: float, *, closed: bool) -> QuadMesh | None:
    frame, walls = _frame(surface), surface.tree()
    along = surface.points @ frame.T
    low, size = along.min(axis=0), numpy.ptp(along, axis=0)
    cells, quads = _box(numpy.maximum(numpy.round(size / quad), 1).astype(int), closed=closed)
    points = (low + cells * size) @ frame
    facing = walls.nearest(points[quads].mean(axis=1))[1]
    if (facing * _across(points, quads)).sum() < 0:
        quads = quads[:, ::-1]
    # On the piece where that folds nothing, else around it.
    on_it = walls.nearest(points)[0].astype(numpy.float64)
    tried = (QuadMesh(places, quads) for places in (on_it, points))
    return next((mesh for mesh in tried if _lies_near(mesh, surface, walls, quad)), None)


def _frame(surface: Surface) -> numpy.ndarray:
    # The axes of the tightest box around the piece, the shortest one last.
    middles = surface.middles()
    away = middles - numpy.average(middles, axis=0, weights=surface.areas)
    frames = [numpy.eye(3), numpy.linalg.eigh((away.T * surface.areas) @ away)[1].T]
    first = surface.normals[surface.areas.argmax()]
    aside = cross(numpy.broadcast_to(first, surface.normals.shape), surface.normals)
    turned = surface.areas * numpy.linalg.norm(aside, axis=1)
    if turned.max() > 0:
        second = unit(aside[turned.argmax()][None])[0]
        frames.append(numpy.stack((first, second, numpy.cross(first, second))))
    sizes = numpy.array([numpy.ptp(surface.points @ frame.T, axis=0) for frame in frames])
    short, middle, long = numpy.sort(sizes, axis=1).T
    best = int((long * middle + middle * short + short * long).argmin())
    return frames[best][numpy.argsort(-sizes[best], kind="stable")]


def _box(counts: numpy.ndarray, *, closed: bool) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The outside of a box of so many cells each way, one unit large, or the sheet in its middle.
    sides = [(axis, end) for axis in range(3) for end in (0, counts[axis])] if closed else [(2, 0)]
    faces = []
    for axis, end in sides:
        one, two = (axis + 1) % 3, (axis + 2) % 3
        across = numpy.indices((counts[one], counts[two])).reshape(2, -1).T
        cells = numpy.full((len(across), 4, 3), end)
        cells[:, :, [one, two]] = across[:, None] + _CORNERS
        faces.append(cells if end else cells[:, ::-1])
    places, quads = numpy.unique(
        numpy.concatenate(faces).reshape(-1, 3), axis=0, return_inverse=True
    )
    places = places / counts
    if not closed:
        places[:, 2] = 0.5
    return places, quads.reshape(-1, 4)


def _across(points: numpy.ndarray, quads: numpy.ndarray) -> numpy.ndarray:
    a, b, c, d = points[quads].transpose(1, 0, 2)
    return cross(c - a, d - b)


def _lies_near(mesh: QuadMesh, surface: Surface, walls: Walls, quad: float) -> bool:
    points, quads = mesh.points, mesh.quads
    if folded_vertices(points, quads).any():
        return False
    laid = Walls(points, numpy.concatenate((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]])))
    places = numpy.concatenate((surface.points, surface.middles()))
    # A hole in the piece is far from the middle of the quads over it.
    away = laid.nearest(places)[3], walls.nearest(points[quads].mean(axis=1))[3]
    return max(map(numpy.max, away)) < _NEAR * quad
