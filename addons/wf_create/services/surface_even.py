# Makes a shape whose sides are nearly alike the exact reflection of one of them: what has no
# counterpart on the other side goes, and a calm surface closes the place where it was.
from dataclasses import dataclass

import numpy

from ..core.mirror import Plane
from .surface_gaps import border_loops
from .surface_mirror import Seam, cut, joined
from .surface_topology import grown, quad_edges, surface_edges, vertex_sum

# Rounds that spread the closing surface out from its rim.
_SPREAD, _ENOUGH = 2_000, 1e-10


@dataclass(frozen=True)
class EvenShape:
    points: numpy.ndarray
    detailed: numpy.ndarray
    triangles: numpy.ndarray
    # The triangles that close the places where something went.
    closing: numpy.ndarray


def evened(
    points: numpy.ndarray,
    detailed: numpy.ndarray,
    triangles: numpy.ndarray,
    apart: numpy.ndarray,
    plane: Plane,
) -> EvenShape:
    # `apart` are the vertices without a counterpart. None of them is on an open border.
    own = numpy.zeros(len(points))
    own[surface_edges(triangles).border] = 1
    given = numpy.column_stack((points, detailed, own))
    part, faces = cut(given, triangles[~apart[triangles].any(axis=1)], [plane])
    on = numpy.abs(part[:, [plane.axis]] - plane.place) < 1e-9
    part[on[:, 0], 3 + plane.axis] = plane.place
    seam = Seam([plane], on)
    plain, whole = joined(part[:, :3], faces, seam)
    relief, _ = joined(part[:, 3:6], faces, seam)
    # The reflections come after the part, in the same order.
    own = numpy.concatenate((part[:, 6], part[~on[:, 0], 6])) > 0
    plain, whole, closing = _closed(plain, whole, own)
    relief = numpy.concatenate((relief, plain[len(relief) :]))
    return EvenShape(plain, relief, whole, closing)


def _closed(
    points: numpy.ndarray, triangles: numpy.ndarray, own: numpy.ndarray
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    ends = points[quad_edges(triangles)]
    edge = float(numpy.median(numpy.linalg.norm(ends[:, 0] - ends[:, 1], axis=1)))
    count, faces, first = len(points), [triangles], len(points)
    pieces = [points]
    for loop in border_loops(triangles):
        if own[loop].any():
            continue
        inside, lid = _lid(points, numpy.array(loop), first, edge)
        pieces.append(inside)
        faces.append(lid)
        first += len(inside)
    points, whole = numpy.concatenate(pieces), numpy.concatenate(faces)
    closing = numpy.arange(len(whole)) >= len(triangles)
    if first > count:
        points = calmed(points, whole, numpy.arange(len(points)) >= count)
    return points, whole, closing


def _lid(
    points: numpy.ndarray, loop: numpy.ndarray, count: int, edge: float
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Rings that shrink towards the middle, numbered from `count`.
    rim = points[loop]
    middle = rim.mean(axis=0)
    rings = max(2, int(numpy.linalg.norm(rim - middle, axis=1).mean() / edge))
    shares = numpy.arange(1, rings)[:, None, None] / rings
    inside = (rim * (1 - shares) + middle * shares).reshape(-1, 3)
    numbers = count + numpy.arange(len(inside)).reshape(rings - 1, -1)
    around = numpy.concatenate((loop[None], numbers))
    ahead = numpy.roll(around, -1, axis=1)
    one, other = around[:-1].ravel(), ahead[:-1].ravel()
    one_in, other_in = around[1:].ravel(), ahead[1:].ravel()
    top = numpy.full(len(loop), count + len(inside))
    lid = numpy.concatenate(
        (
            numpy.stack((one, other, other_in), axis=1),
            numpy.stack((one, other_in, one_in), axis=1),
            numpy.stack((around[-1], ahead[-1], top), axis=1),
        )
    )
    return numpy.concatenate((inside, middle[None])), lid


def calmed(points: numpy.ndarray, triangles: numpy.ndarray, free: numpy.ndarray) -> numpy.ndarray:
    # The free vertices go where the surface bends the least, over the rim as well.
    # Conjugate gradients on the squares of how far each one is from the mean of its neighbours.
    pairs = quad_edges(triangles)
    near = grown(free, pairs, 2)
    used = numpy.flatnonzero(near)
    renamed = numpy.full(len(points), -1)
    renamed[used] = numpy.arange(len(used))
    asked = grown(free, pairs)[used]
    pairs, free = renamed[pairs[near[pairs].all(axis=1)]], free[used]
    first, second = pairs.T
    size = len(used)
    degree = numpy.bincount(pairs.ravel(), minlength=size)[:, None]

    def bent(places: numpy.ndarray) -> numpy.ndarray:
        beside = vertex_sum(size, first, places[second]) + vertex_sum(size, second, places[first])
        return (places - beside / degree) * asked[:, None]

    def back(values: numpy.ndarray) -> numpy.ndarray:
        shared = values / degree
        beside = vertex_sum(size, first, shared[second]) + vertex_sum(size, second, shared[first])
        return (values - beside) * free[:, None]

    placed = points[used]
    left_over = -back(bent(placed))
    direction, size_left = left_over, (left_over**2).sum()
    enough = _ENOUGH * size_left
    for _ in range(_SPREAD):
        if size_left <= enough:
            break
        step = bent(direction)
        amount = size_left / (step**2).sum()
        placed = placed + amount * direction
        left_over = left_over - amount * back(step)
        following = (left_over**2).sum()
        direction = left_over + following / size_left * direction
        size_left = following
    points = points.copy()
    points[used] = placed
    return points
