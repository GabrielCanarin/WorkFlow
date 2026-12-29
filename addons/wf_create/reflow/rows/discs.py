# Discs of quads that stand out of a mesh or are hollow, found by the library.
import ctypes
from dataclasses import dataclass

import numpy

from ...services.surface_topology import quad_vertex_normals
from ..native import LIBRARY, THREADS, address, as_doubles, as_indices
from ..quad_mesh import QuadMesh


@dataclass(frozen=True)
class DiscLimits:
    rounds: int
    most_quads: int
    longest_rim: int
    fewest_in_rim: int
    most_in_rim: int
    # How many times the area of a flat disc with the same rim.
    surplus: float
    # Only for hollows: in quads, and the share of the wall that looks at another one.
    widest_mouth: float = 0.0
    wall_share: float = 0.0


@dataclass(frozen=True)
class Disc:
    # Lengths and areas in quads.
    surplus: float
    area: float
    around: float
    # The mean cosine between the way in from the rim and the normal there: below zero on what
    # stands out.
    openness: float
    rim: list[int]
    quads: numpy.ndarray


def discs(
    mesh: QuadMesh,
    inside: numpy.ndarray,
    quad: float,
    limits: DiscLimits,
    walls: numpy.ndarray | None = None,
) -> list[Disc]:
    # The best first. With `walls`, the quads that look at another wall close by, it is hollows that
    # are looked for, else what stands out.
    points, quads = as_doubles(mesh.points), as_indices(mesh.quads)
    normals = as_doubles(quad_vertex_normals(mesh.points, mesh.quads))
    counts = as_indices(
        [
            limits.rounds,
            limits.most_quads,
            limits.longest_rim,
            limits.fewest_in_rim,
            limits.most_in_rim,
        ]
    )
    measures = as_doubles([quad, limits.surplus, limits.widest_mouth, limits.wall_share])
    chosen = [None if marks is None else marks.astype(numpy.int8) for marks in (inside, walls)]
    found = ctypes.c_void_p(
        LIBRARY.discs_new(
            len(points),
            address(points),
            address(normals),
            len(quads),
            address(quads),
            *map(address, (*chosen, counts, measures)),
            THREADS,
        )
    )
    try:
        return [_disc(found, number) for number in range(LIBRARY.discs_count(found))]
    finally:
        LIBRARY.discs_free(found)


def _disc(found: ctypes.c_void_p, number: int) -> Disc:
    sizes = numpy.zeros(2, dtype=numpy.int32)
    LIBRARY.disc_size(found, number, address(sizes))
    rim, quads = (numpy.empty(size, dtype=numpy.int32) for size in sizes)
    measures = numpy.empty(4)
    LIBRARY.disc_copy(found, number, *map(address, (measures, rim, quads)))
    return Disc(*measures.tolist(), rim.tolist(), quads.astype(numpy.int64))
