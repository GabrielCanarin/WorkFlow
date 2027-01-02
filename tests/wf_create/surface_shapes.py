# Surfaces with a known shape, as triangles facing outwards: grid, cube, cylinder, torus and sheet.
import math

import numpy
from quad_doubles import torus

from wf_create.services.surface_topology import Surface, joined


def flat(across: int, along: int) -> tuple[numpy.ndarray, numpy.ndarray]:
    x, y = numpy.meshgrid(numpy.arange(across + 1), numpy.arange(along + 1), indexing="ij")
    points = numpy.stack((x, y, numpy.zeros_like(x)), axis=2).reshape(-1, 3).astype(float)
    corner = (numpy.arange(across)[:, None] * (along + 1) + numpy.arange(along)).reshape(-1)
    quads = numpy.stack((corner, corner + along + 1, corner + along + 2, corner + 1), axis=1)
    return points, _split(quads)


def _split(quads: numpy.ndarray) -> numpy.ndarray:
    return numpy.concatenate((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))


def plate(
    thick: float = 0.05, across: int = 10, along: int = 10
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Closed: two sheets, the upper one from the origin on, and the rim between them.
    points, triangles = flat(across, along)
    under = points - (0, 0, thick)
    starts = [(i, 0) for i in range(across)] + [(across, j) for j in range(along)]
    starts += [(across - i, along) for i in range(across)] + [(0, along - j) for j in range(along)]
    around = numpy.array([x * (along + 1) + y for x, y in starts])
    ends, below = numpy.roll(around, -1), len(points)
    rim = numpy.concatenate(
        (
            numpy.stack((ends, around, around + below), axis=1),
            numpy.stack((ends, around + below, ends + below), axis=1),
        )
    )
    faces = numpy.concatenate((triangles, triangles[:, ::-1] + below, rim))
    return numpy.concatenate((points, under)), faces


def welded(points: numpy.ndarray, triangles: numpy.ndarray) -> Surface:
    _, first, same = numpy.unique(
        numpy.round(points, 6), axis=0, return_index=True, return_inverse=True
    )
    return Surface.of(points[first], same.reshape(-1)[triangles])


def cube(side: int = 20) -> Surface:
    # From -1 to 1, with `side` squares along each edge.
    points, triangles = flat(side, side)
    face = points / side * 2 - (1, 1, 0)
    pieces, corners = [], []
    for axis in range(3):
        for way in (1, -1):
            placed = numpy.zeros_like(face)
            placed[:, axis] = way
            placed[:, (axis + 1) % 3] = face[:, 0]
            placed[:, (axis + 2) % 3] = face[:, 1] * way
            corners.append(triangles + len(points) * len(pieces))
            pieces.append(placed)
    return welded(numpy.concatenate(pieces), numpy.concatenate(corners))


def cylinder(around: int = 60, along: int = 40, height: float = 4.0) -> Surface:
    # Radius 1, open at both ends.
    points, triangles = flat(around, along)
    angle = points[:, 0] / around * math.tau
    points = numpy.stack(
        (numpy.cos(angle), numpy.sin(angle), points[:, 1] / along * height), axis=1
    )
    return welded(points, triangles)


def ring(around: int = 96, across: int = 48) -> Surface:
    mesh = torus(around, across)
    return Surface.of(numpy.array(mesh.vertices), numpy.array(mesh.triangles))


def block_with_hole(hole: int, side: int = 12) -> Surface:
    # A block one unit thick with a square hole through the middle, `hole` units wide.
    low, high = (side - hole) // 2, (side + hole) // 2
    solid = numpy.ones((side, side), dtype=bool)
    solid[low:high, low:high] = False
    quads = []
    for x, y in numpy.argwhere(solid).tolist():
        a, b, c, d = (x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)
        quads.append([(*a, 1), (*b, 1), (*c, 1), (*d, 1)])
        quads.append([(*d, 0), (*c, 0), (*b, 0), (*a, 0)])
        beside = ((x, y - 1), a, b), ((x + 1, y), b, c), ((x, y + 1), c, d), ((x - 1, y), d, a)
        for (i, j), start, end in beside:
            if not (0 <= i < side and 0 <= j < side and solid[i, j]):
                quads.append([(*start, 0), (*end, 0), (*end, 1), (*start, 1)])
    points = numpy.array(quads, dtype=float).reshape(-1, 3)
    return welded(points, _split(numpy.arange(len(points)).reshape(-1, 4)))


def finer(points: numpy.ndarray, triangles: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Every triangle as four.
    a, b, c = (points[triangles[:, at]] for at in range(3))
    ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
    corners = [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
    found = numpy.stack([numpy.stack(each, axis=1) for each in corners], axis=1).reshape(-1, 3)
    return joined(found, numpy.arange(len(found)).reshape(-1, 3))


def tunnels(points: numpy.ndarray, triangles: numpy.ndarray) -> int:
    # Of a closed surface in one piece, from the count of its vertices, edges and triangles.
    used = len(numpy.unique(triangles))
    return (2 - (used - len(triangles) * 3 // 2 + len(triangles))) // 2
