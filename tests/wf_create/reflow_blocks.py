# Meshes of the unit squares round some cells of a grid: blocks with tunnels, pits and tongues. And
# plates that are two sheets.
from collections.abc import Iterable
from itertools import product

import numpy
from quad_sheets import quad_sheet
from reflow_tubes import moved, together

from wf_create.reflow.quad_mesh import QuadMesh, edges_of

Cell = tuple[int, int, int]
# The quads along a side of `two_sheets`.
SIDE = 6


def cells(*ranges: tuple[int, int]) -> set[Cell]:
    return set(product(*(range(*limits) for limits in ranges)))


def block_of(filled: Iterable[Cell]) -> QuadMesh:
    filled, quads = set(filled), []
    for cell in sorted(filled):
        for axis, up in product(range(3), (0, 1)):
            beside = tuple(at + (2 * up - 1) * (i == axis) for i, at in enumerate(cell))
            if beside in filled:
                continue
            square = [(0, 0), (1, 0), (1, 1), (0, 1)]
            corners = [numpy.roll((*corner, up), axis + 1) for corner in square[:: 2 * up - 1]]
            quads.append([tuple((corner + cell).tolist()) for corner in corners])
    points, quads = numpy.unique(numpy.array(quads).reshape(-1, 3), axis=0, return_inverse=True)
    return QuadMesh(points.astype(float), quads.reshape(-1, 4))


def handles(mesh: QuadMesh) -> int:
    # Of a closed mesh in one piece.
    used = len(numpy.unique(mesh.quads))
    return (2 - (used - len(edges_of(mesh.quads)) + len(mesh.quads))) // 2


def two_sheets(apart: float) -> QuadMesh:
    # A plate without edges: the upper wall looks up, the lower one down.
    points, quads = quad_sheet(SIDE, SIDE)
    below = moved(QuadMesh(points, quads[:, ::-1]), (0, 0, -apart))
    return together(QuadMesh(points, quads), below)


def with_one_through(mesh: QuadMesh) -> numpy.ndarray:
    # A vertex in the middle of the upper wall goes down through the lower one.
    points = mesh.points.copy()
    points[(SIDE + 1) * 3 + 3, 2] -= 0.8
    return points
