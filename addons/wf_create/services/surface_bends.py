# How much a surface bends at each vertex, and which way.
from dataclasses import dataclass

import numpy

from .surface_topology import Surface, cross, neighbour_mean, unit, vertex_sum

_BLUR = 4
# To find the creases the blur reaches this far in quads: farther would join two close corners.
_CREASE_BLUR, _MOST_BLUR = 0.68, 12


@dataclass(frozen=True)
class Curvature:
    # The bends of the surface at each vertex, from the most concave to the most convex, and the
    # direction of each one in the columns.
    bends: numpy.ndarray
    directions: numpy.ndarray


def surface_curvature(surface: Surface) -> Curvature:
    # Calm around a sharp corner, where the bends of its two sides partly cancel each other.
    count, corners = len(surface.points), surface.triangles.ravel()
    weights = numpy.repeat(surface.areas, 3)
    at_vertex = _vertex_normals(surface)
    across, along = _frames(surface)
    a, b, c = _triangle_bends(surface, at_vertex, across, along)
    flat = numpy.stack((a, b, b, c), axis=1).reshape(-1, 2, 2)
    frame = numpy.stack((across, along), axis=2)
    bends = numpy.einsum("fai,fij,fbj->fab", frame, flat, frame).reshape(-1, 9)
    bends *= surface.areas[:, None]
    total = vertex_sum(count, corners, numpy.repeat(bends, 3, axis=0))
    tensor = total / numpy.maximum(numpy.bincount(corners, weights, count), 1e-30)[:, None]
    for _ in range(_BLUR):
        tensor = 0.5 * tensor + 0.5 * neighbour_mean(tensor, surface.edges.pairs)
    flatten = numpy.eye(3) - at_vertex[:, :, None] * at_vertex[:, None, :]
    return Curvature(*numpy.linalg.eigh(flatten @ tensor.reshape(-1, 3, 3) @ flatten))


def crease_curvature(surface: Surface, quad: float) -> Curvature:
    # The whole bend of a corner, however sharp: what is carried from one place to another turns
    # with the surface. Each bend is its mean and, as a complex number at twice the angle, how far
    # and which way it leaves the mean.
    count, corners = len(surface.points), surface.triangles.ravel()
    normals = _vertex_normals(surface)
    across, along = _frames(surface)
    a, b, c = _triangle_bends(surface, normals, across, along)
    side = _any_side(normals)

    weights = numpy.repeat(surface.areas, 3)
    faces = numpy.repeat(numpy.arange(len(surface.triangles)), 3)
    turned = _turn(surface.normals[faces], across[faces], normals[corners], side[corners])
    leaving = numpy.repeat((a - c) / 2 + 1j * b, 3) * turned * weights
    total = numpy.maximum(numpy.bincount(corners, weights, count), 1e-30)
    mean = numpy.bincount(corners, numpy.repeat((a + c) / 2, 3) * weights, count) / total
    leaving = _summed(corners, leaving, count) / total

    ends = surface.points[surface.edges.pairs]
    edge = numpy.linalg.norm(ends[:, 0] - ends[:, 1], axis=1).mean()
    rounds = min(max(round((_CREASE_BLUR * quad / edge) ** 2), 1), _MOST_BLUR)
    here, there = numpy.concatenate((surface.edges.pairs, surface.edges.pairs[:, ::-1])).T
    turned = _turn(normals[there], side[there], normals[here], side[here])
    around = numpy.maximum(numpy.bincount(here, minlength=count), 1)
    for _ in range(rounds):
        mean = 0.5 * mean + 0.5 * numpy.bincount(here, mean[there], count) / around
        leaving = 0.5 * leaving + 0.5 * _summed(here, leaving[there] * turned, count) / around

    way = numpy.exp(0.5j * numpy.angle(leaving))[:, None]
    most = way.real * side + way.imag * cross(normals, side)
    size = numpy.abs(leaving)
    bends = numpy.stack((mean - size, numpy.zeros(count), mean + size), axis=1)
    directions = numpy.stack((cross(normals, most), normals, most), axis=2)
    order = numpy.argsort(bends, axis=1)
    return Curvature(
        numpy.take_along_axis(bends, order, axis=1),
        numpy.take_along_axis(directions, order[:, None, :], axis=2),
    )


def _vertex_normals(surface: Surface) -> numpy.ndarray:
    weighted = numpy.repeat(surface.normals * surface.areas[:, None], 3, axis=0)
    return unit(vertex_sum(len(surface.points), surface.triangles.ravel(), weighted))


def _frames(surface: Surface) -> tuple[numpy.ndarray, numpy.ndarray]:
    first, second = surface.points[surface.triangles[:, :2]].transpose(1, 0, 2)
    across = unit(second - first)
    return across, cross(surface.normals, across)


def _any_side(normals: numpy.ndarray) -> numpy.ndarray:
    # Some direction square to each normal: across the axis it leans on the least.
    least = numpy.eye(3)[numpy.abs(normals).argmin(axis=1)]
    return unit(cross(normals, least))


def _turn(
    normals: numpy.ndarray, sides: numpy.ndarray, onto: numpy.ndarray, side: numpy.ndarray
) -> numpy.ndarray:
    # What a bend is multiplied by when the surface turns from one normal onto another.
    axis = cross(normals, onto)
    alike = (normals * onto).sum(axis=1)[:, None]
    once = cross(axis, sides)
    moved = sides + once + cross(axis, once) / numpy.maximum(1 + alike, 1e-6)
    angle = (moved * side).sum(axis=1) + 1j * (moved * cross(onto, side)).sum(axis=1)
    return (angle / numpy.maximum(numpy.abs(angle), 1e-30)) ** 2


def _summed(indices: numpy.ndarray, values: numpy.ndarray, count: int) -> numpy.ndarray:
    return numpy.bincount(indices, values.real, count) + 1j * numpy.bincount(
        indices, values.imag, count
    )


def _triangle_bends(
    surface: Surface, at_vertex: numpy.ndarray, across: numpy.ndarray, along: numpy.ndarray
) -> numpy.ndarray:
    # Each triangle's bend explains, as well as it can, how the normal turns along its edges.
    points, triangles = surface.points, surface.triangles
    rows, turns = [], []
    for corner in range(3):
        start, end = triangles[:, corner], triangles[:, (corner + 1) % 3]
        step, turn = points[end] - points[start], at_vertex[end] - at_vertex[start]
        u, v = (step * across).sum(axis=1), (step * along).sum(axis=1)
        nothing = numpy.zeros_like(u)
        rows += [numpy.stack((u, v, nothing), axis=1), numpy.stack((nothing, u, v), axis=1)]
        turns += [(turn * across).sum(axis=1), (turn * along).sum(axis=1)]
    equations, results = numpy.stack(rows, axis=1), numpy.stack(turns, axis=1)
    normal_equations = numpy.einsum("fki,fkj->fij", equations, equations)
    normal_equations += 1e-9 * (surface.areas.mean() + 1e-30) * numpy.eye(3)
    right_side = numpy.einsum("fki,fk->fi", equations, results)[..., None]
    return numpy.linalg.solve(normal_equations, right_side)[..., 0].T
