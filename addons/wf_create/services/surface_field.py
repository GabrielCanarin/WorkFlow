# The direction the quads run in at every triangle: along the creases and rings, following the
# bends of the surface elsewhere, and turning as little as possible in between. Where the quads
# change size, rows run straight on a surface stretched until all the quads on it are alike.
from dataclasses import dataclass

import numpy

from .polylines import Line, point_tree, samples
from .surface_lines import Curvature
from .surface_topology import Edges, Surface, cross, unit

# How far, in quads, the bends and the lines hold the direction against its neighbours.
_BEND_REACH, _LINE_REACH = 3.0, 0.7
_FAINT_BEND = 0.12
_LINE_PULL = 4.0
_HARD = 1e3
_MAX_STRETCH = 5.0
# The most a row turns from one triangle to the next (radians) to make room for larger quads, and
# the growth per quad from which the bends give way to it.
_MAX_TURN, _GIVING_WAY = 0.5, 0.05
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


def quad_directions(  # noqa: PLR0913 - the surface, what guides the quads and their size
    surface: Surface,
    curvature: Curvature,
    lines: list[Line],
    hard: numpy.ndarray,
    quad: float,
    *,
    sizes: numpy.ndarray | None = None,
) -> numpy.ndarray:
    # `hard` are edges the quads must follow; `lines` only pull on the triangles around them.
    # `sizes` are the side of the quads at each vertex, where `quad` is 1.
    points, edges = surface.points, surface.edges
    frames = _frames(surface)
    wanted, hold = _bends(surface.triangles, frames, curvature, quad)
    if sizes is not None:
        growth = numpy.log(sizes)
        firmness = 1 / (1 + (_slope(surface, growth) * quad / _GIVING_WAY) ** 2)
        wanted, hold = wanted * firmness, hold * firmness
    near, direction = _lines(surface, lines, quad)
    pull = _LINE_PULL * near * frames.areas / (_LINE_REACH * quad) ** 2
    left_over = 1 - numpy.minimum(1, 2 * near)
    wanted = wanted * left_over + pull * frames.number(direction)
    hold = hold * left_over + pull

    step = points[edges.pairs[:, 1]] - points[edges.pairs[:, 0]]
    turn = frames.number(step, edges.left) * frames.number(step, edges.right).conj()
    link = _links(surface, step)
    if sizes is not None:
        turn = turn * numpy.exp(4j * _spreading(surface, growth, link))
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


def _lines(surface: Surface, lines: list[Line], quad: float) -> tuple[numpy.ndarray, numpy.ndarray]:
    # How close each triangle is to a line, from 0 to 1, and the way that line runs.
    near = numpy.zeros(len(surface.triangles))
    direction = numpy.zeros((len(surface.triangles), 3))
    places, along = samples(lines, quad / 4)
    if not len(places):
        return near, direction
    tree = point_tree(places)
    reach = _LINE_REACH * quad
    for face, middle in enumerate(surface.middles().tolist()):
        _, index, distance = tree.find(middle)
        if distance < reach:
            near[face] = 1 - distance / reach
            direction[face] = along[index]
    return near, direction


def _links(surface: Surface, step: numpy.ndarray) -> numpy.ndarray:
    points, edges, middles = surface.points, surface.edges, surface.middles()
    centre = (points[edges.pairs[:, 0]] + points[edges.pairs[:, 1]]) / 2
    apart = numpy.linalg.norm(middles[edges.left] - centre, axis=1)
    apart += numpy.linalg.norm(middles[edges.right] - centre, axis=1)
    length = numpy.linalg.norm(step, axis=1)
    return numpy.minimum(length / numpy.maximum(apart, 1e-30), _MAX_STRETCH)


def _slope(surface: Surface, values: numpy.ndarray) -> numpy.ndarray:
    corners = surface.points[surface.triangles]
    total = numpy.zeros((len(corners), 3))
    for corner in range(3):
        opposite = corners[:, (corner + 2) % 3] - corners[:, (corner + 1) % 3]
        total += cross(surface.normals, opposite) * values[surface.triangles[:, corner], None]
    return numpy.linalg.norm(total, axis=1) / numpy.maximum(2 * surface.areas, 1e-30)


def _spreading(surface: Surface, growth: numpy.ndarray, link: numpy.ndarray) -> numpy.ndarray:
    # How much a straight row turns across each edge once every quad is stretched to the same size.
    edges = surface.edges
    first, second = edges.pairs.T
    forward = surface.triangles[edges.left, edges.left_corner] == first
    turned = (growth[second] - growth[first]) / numpy.maximum(link, 1e-30)
    return numpy.clip(turned, -_MAX_TURN, _MAX_TURN) * numpy.where(forward, 1, -1)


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

    def applied(field: numpy.ndarray) -> numpy.ndarray:
        one, other = to_left * field[right], to_right * field[left]
        real = numpy.bincount(left, one.real, count) + numpy.bincount(right, other.real, count)
        turned = numpy.bincount(left, one.imag, count) + numpy.bincount(right, other.imag, count)
        return weight * field - real - 1j * turned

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
        settled = _ENOUGH * numpy.linalg.norm(field)
        if step % _CHECK_EVERY == 0 and numpy.linalg.norm(scaled) < settled:
            break
        following = numpy.vdot(left_over, scaled).real
        direction = scaled + following / size * direction
        size = following
    return field
