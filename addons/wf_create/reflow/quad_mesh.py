# A mesh of quads as arrays, and the edges of any mesh of faces.
from collections.abc import Sequence
from dataclasses import dataclass

import numpy


@dataclass(frozen=True)
class QuadMesh:
    points: numpy.ndarray
    quads: numpy.ndarray


def put_together(meshes: Sequence[QuadMesh]) -> QuadMesh:
    # As one mesh, none of them joined to another.
    first = numpy.cumsum([0, *(len(mesh.points) for mesh in meshes)])
    return QuadMesh(
        numpy.concatenate([numpy.zeros((0, 3)), *(mesh.points for mesh in meshes)]),
        numpy.concatenate(
            [
                numpy.zeros((0, 4), dtype=numpy.int64),
                *(mesh.quads + start for mesh, start in zip(meshes, first, strict=False)),
            ]
        ),
    )


def edges_of(faces: numpy.ndarray) -> numpy.ndarray:
    # Every edge once, the smaller vertex first, in order.
    return unique_pairs(_sides(faces))


def edge_uses(faces: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The same edges, and how many faces each one has.
    numbers, base = _numbered(numpy.sort(_sides(faces), axis=1))
    edges, uses = numpy.unique(numbers, return_counts=True)
    return _pairs(edges, base), uses


def torn_edges(mesh: QuadMesh) -> int:
    # How many do not lie between two quads.
    return int((edge_uses(mesh.quads)[1] != 2).sum())


def unique_pairs(pairs: numpy.ndarray, *, directed: bool = False) -> numpy.ndarray:
    pairs = numpy.asarray(pairs, dtype=numpy.int64)
    numbers, base = _numbered(pairs if directed else numpy.sort(pairs, axis=1))
    return _pairs(numpy.unique(numbers), base)


def median_edge(mesh: QuadMesh) -> float:
    edges = edges_of(mesh.quads)
    ways = mesh.points[edges[:, 0]] - mesh.points[edges[:, 1]]
    return float(numpy.median(numpy.linalg.norm(ways, axis=1)))


def _sides(faces: numpy.ndarray) -> numpy.ndarray:
    faces = numpy.asarray(faces, dtype=numpy.int64)
    return numpy.stack((faces.ravel(), numpy.roll(faces, -1, axis=1).ravel()), axis=1)


def _numbered(pairs: numpy.ndarray) -> tuple[numpy.ndarray, int]:
    # One number for each pair sorts ten times faster than the pair.
    base = int(pairs[:, 1].max(initial=0)) + 1
    return pairs[:, 0] * base + pairs[:, 1], base


def _pairs(numbers: numpy.ndarray, base: int) -> numpy.ndarray:
    return numpy.stack(numpy.divmod(numbers, base), axis=1)
