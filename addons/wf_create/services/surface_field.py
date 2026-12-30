# The direction the quads run in at every triangle: along the creases and rings, following the
# bends of the surface elsewhere, and turning as little as possible in between.
from collections.abc import Sequence
from dataclasses import dataclass

import numpy

from .polylines import Line, point_tree, samples
from .surface_lines import Curvature
from .surface_topology import Edges, Surface, cross, unit

# How far, in quads, the bends and the lines hold the direction against its neighbours. A line the
# user drew also turns the rows beside it, which is what makes rings of them.
_BEND_REACH, _LINE_REACH, _DRAWN_REACH = 3.0, 0.7, 1.5
_FAINT_BEND = 0.12
_LINE_PULL = 4.0
_HARD = 1e3
_MAX_STRETCH = 5.0
_ROUNDS, _CHECK_EVERY, _ENOUGH = 1_500, 10, 3e-5


@dataclass(frozen=True)
class _Frames:
    # An axis pair on each triangle. A direction becomes a number that is the same for its four
    # quarter turns, because a quad has no front.
    areas: numpy.ndarray
    across: numpy.ndarray
    along: numpy.ndarray

    def number(self, vectors: numpy.ndarray, faces: numpy.ndarray | None = None) -> numpy.ndarray:
        chosen = slice(None) if faces is None else faces
        x = (vectors * self.across[chosen]).sum(axis=1)
        y = (vectors * self.along[chosen]).sum(axis=1)
        return numpy.exp(4j * numpy.arctan2(y, x))


def _frames(surface: Surface) -> _Frames:
    first, second = surface.points[surface.triangles[:, :2]].transpose(1, 0, 2)
    across = unit(second - first)
    return _Frames(surface.areas, across, cross(surface.normals, across))


def quad_directions(  # noqa: PLR0913 - the surface and all that turns the quads on it
    surface: Surface,
    curvature: Curvature,
    lines: list[Line],
    hard: numpy.ndarray,
    quad: float,
    *,
    drawn: Sequence[Line] = (),
) -> numpy.ndarray:
    # `hard` are edges the quads must follow; `lines` and `drawn`, the ones of the user, only pull
    # on the triangles around them.
    points, edges = surface.points, surface.edges
    frames = _frames(surface)
    wanted, hold = _bends(surface.triangles, frames, curvature, quad)
    for group, reach in ((lines, _LINE_REACH * quad), (drawn, _DRAWN_REACH * quad)):
        near, direction = _lines(surface, group, reach, quad)
        pull = _LINE_PULL * near * frames.areas / reach**2
        left_over = 1 - numpy.minimum(1, 2 * near)
        wanted = wanted * left_over + pull * frames.number(direction)
        hold = hold * left_over + pull

    step = points[edges.pairs[:, 1]] - points[edges.pairs[:, 0]]
    turn = frames.number(step, edges.left) * frames.number(step, edges.right).conj()
    link = _links(surface, step)
    firm = _HARD * float(link.mean())
    followed = _among(edges.pairs, hard, len(points))
    for faces, chosen in ((edges.left, followed), (edges.right, followed)):
        wanted[faces[chosen]] = firm * frames.number(step[chosen], faces[chosen])
        hold[faces[chosen]] = firm
    link = numpy.where(followed, 1e-6 * link, link)
    rim = points[edges.border[:, 1]] - points[edges.border[:, 0]]
    wanted[edges.border_face] = firm * frames.number(rim, edges.border_face)
    hold[edges.border_face] = firm

    angle = numpy.angle(_smoothest(edges, link, turn, wanted, hold)) / 4
    return numpy.cos(angle)[:, None] * frames.across + numpy.sin(angle)[:, None] * frames.along


def irregular_vertices(surface: Surface, directions: numpy.ndarray) -> numpy.ndarray:
    # Where the directions around a vertex do not close: no regular grid can cover it.
    points, triangles, edges = surface.points, surface.triangles, surface.edges
    frames = _frames(surface)
    number = frames.number(directions)
    step = points[edges.pairs[:, 1]] - points[edges.pairs[:, 0]]
    turn = frames.number(step, edges.left) * frames.number(step, edges.right).conj()
    turned = numpy.angle(turn * number[edges.right] * number[edges.left].conj())
    forward = triangles[edges.left, edges.left_corner] == edges.pairs[:, 0]
    turned = numpy.where(forward, turned, -turned)

    count = len(points)
    angles = numpy.zeros(count)
    for corner in range(3):
        here = points[triangles[:, corner]]
        one = points[triangles[:, (corner + 1) % 3]] - here
        other = points[triangles[:, (corner + 2) % 3]] - here
        opening = numpy.linalg.norm(cross(one, other), axis=1)
        opening = numpy.arctan2(opening, (one * other).sum(axis=1))
        angles += numpy.bincount(triangles[:, corner], opening, count)
    total = 4 * (2 * numpy.pi - angles)
    total += numpy.bincount(edges.pairs[:, 0], turned, count)
    total -= numpy.bincount(edges.pairs[:, 1], turned, count)
    irregular = numpy.rint(total / (2 * numpy.pi)) != 0
    irregular[edges.border] = False
    return numpy.flatnonzero(irregular)


def _among(pairs: numpy.ndarray, chosen: numpy.ndarray, count: int) -> numpy.ndarray:
    return numpy.isin(pairs[:, 0] * count + pairs[:, 1], chosen[:, 0] * count + chosen[:, 1])


def _bends(
    triangles: numpy.ndarray, frames: _Frames, curvature: Curvature, quad: float
) -> tuple[numpy.ndarray, numpy.ndarray]:
    size = numpy.abs(curvature.bends)
    order = numpy.argsort(size, axis=1)
    vertices = numpy.arange(len(size))
    direction = curvature.directions[vertices, :, order[:, 2]]
    uneven = (size[vertices, order[:, 2]] - size[vertices, order[:, 1]]) * quad
    trust = uneven**2 / (uneven**2 + _FAINT_BEND**2)
    wanted = sum(
        trust[triangles[:, corner]] * frames.number(direction[triangles[:, corner]])
        for corner in range(3)
    )
    wanted = wanted / 3 * frames.areas / (_BEND_REACH * quad) ** 2
    return wanted, numpy.abs(wanted)


def _lines(
    surface: Surface, lines: Sequence[Line], reach: float, quad: float
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # How close each triangle is to a line, from 0 to 1, and the way that line runs.
    near = numpy.zeros(len(surface.triangles))
    direction = numpy.zeros((len(surface.triangles), 3))
    places, along = samples(lines, quad / 4)
    if not len(places):
        return near, direction
    tree = point_tree(places)
    nearest, away = tree.nearest(surface.middles())
    close = away < reach
    near[close] = 1 - away[close] / reach
    direction[close] = along[nearest[close]]
    return near, direction


def _links(surface: Surface, step: numpy.ndarray) -> numpy.ndarray:
    points, edges, middles = surface.points, surface.edges, surface.middles()
    centre = (points[edges.pairs[:, 0]] + points[edges.pairs[:, 1]]) / 2
    apart = numpy.linalg.norm(middles[edges.left] - centre, axis=1)
    apart += numpy.linalg.norm(middles[edges.right] - centre, axis=1)
    length = numpy.linalg.norm(step, axis=1)
    return numpy.minimum(length / numpy.maximum(apart, 1e-30), _MAX_STRETCH)


def _smoothest(
    edges: Edges,
    link: numpy.ndarray,
    turn: numpy.ndarray,
    wanted: numpy.ndarray,
    hold: numpy.ndarray,
) -> numpy.ndarray:
    # Conjugate gradients on: neighbours alike, each one close to what it wants.
    count = len(hold)
    left, right = edges.left, edges.right
    weight = numpy.bincount(left, link, count) + numpy.bincount(right, link, count)
    weight += hold + 1e-9 * (link.mean() if len(link) else 1.0)
    to_left, to_right = link * turn, link * turn.conj()

    # The triangle past each side of a triangle and what it passes on: itself and nothing where
    # there is none.
    beside = numpy.repeat(numpy.arange(count)[:, None], 3, axis=1)
    passed = numpy.zeros((count, 3), dtype=complex)
    beside[left, edges.left_corner], passed[left, edges.left_corner] = right, to_left
    beside[right, edges.right_corner], passed[right, edges.right_corner] = left, to_right

    def applied(field: numpy.ndarray) -> numpy.ndarray:
        return weight * field - numpy.einsum("ij,ij->i", passed, field[beside])

    field = numpy.zeros(count, dtype=complex)
    left_over = wanted.astype(complex)
    scaled = left_over / weight
    direction, size = scaled, numpy.vdot(left_over, scaled).real
    for step in range(_ROUNDS):
        if size <= 0:
            break
        pushed = applied(direction)
        amount = size / numpy.vdot(direction, pushed).real
        field = field + amount * direction
        left_over = left_over - amount * pushed
        scaled = left_over / weight
        # Against the field itself, which is faint where the surface has no main bend.
        if step % _CHECK_EVERY == 0 and (
            numpy.linalg.norm(scaled) < _ENOUGH * numpy.linalg.norm(field)
        ):
            break
        following = numpy.vdot(left_over, scaled).real
        direction = scaled + following / size * direction
        size = following
    return field
