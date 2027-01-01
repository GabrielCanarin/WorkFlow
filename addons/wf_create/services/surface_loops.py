# Turns a closed line drawn on a wall into loops of edges, as an artist does for an elbow, a knee
# or an eye: the quads inside it are inset, so that one ring lies on the line and another inside it.
# The rows that came straight in go around.
import itertools
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Self

import numpy

from ..core.mirror import Plane
from ..core.quad_fillings import filled, fillings
from .polylines import Line, point_tree, reflected, resampled, smoothed
from .surface_drawn import with_reflections
from .surface_topology import (
    Walls,
    corner_shape,
    cross,
    outline_of,
    quad_edges,
    quad_vertex_normals,
    unit,
    vertex_sum,
)

# The points a line is read at, and the rounds that take the shake of the hand out of it.
_SAMPLES, _BLUR = 128, 12
# How large the quads that are inset may be beside the line, and how large they are at best: the
# rings push the quads around them out.
_SCALES, _BEST_SCALE = numpy.linspace(0.6, 2.4, 19), 1.1
_FEWEST, _MOST, _MOST_REFILLED = 6, 120, 32
# What makes one patch worse than another beside its size: another shape than the line, fewer edges
# than eight, irregular vertices, and more or fewer corners than four.
_UNLIKE, _COARSE, _IRREGULAR, _CORNER, _ROUND = 2.0, 0.25, 0.12, 0.1, 8
# How far the inner ring goes towards the middle, at most.
_INNER = 0.42
_ROUNDS, _STEP, _LAY_EVERY = 24, 0.5, 4
# How freely the vertices outside the line move, from the ones beside it on.
_BESIDE = (1.0, 0.7, 0.35)
# How freely the ring leaves the line: not at all, a little, or enough to even out one drawn over a
# bump.
SLACK = (0.0, 0.3, 0.7)
# Vertices where the shape has an edge stay on it. As the cosine between two quads.
_EDGE = 0.7
# The sine of the sharpest corner wanted, and of the sharpest there may be.
_SHARP, SHARPEST = 0.25, 0.08
# How much of its sine a corner may lose and still count as it was.
_LOST = 0.1


@dataclass(frozen=True)
class _Loop:
    # The first point does not come again at the end. The line goes around the way it faces.
    points: numpy.ndarray
    middle: numpy.ndarray
    facing: numpy.ndarray
    # Two directions across the way it faces, and the line seen that way from its middle.
    axes: numpy.ndarray
    flat: numpy.ndarray

    @classmethod
    def of(cls, line: Line, surface: Walls) -> Self:
        points = smoothed(resampled(line, line.length / _SAMPLES), _BLUR).points[:-1]
        middle = points.mean(axis=0)
        around = cross(points - middle, numpy.roll(points, -1, axis=0) - middle).sum(axis=0)
        points, ways, _, _ = surface.nearest(points)
        if (ways @ around).sum() < 0:
            points, around = points[::-1], -around
        facing = around / (numpy.linalg.norm(around) + 1e-20)
        side = numpy.cross(facing, numpy.eye(3)[numpy.abs(facing).argmin()])
        side /= numpy.linalg.norm(side)
        axes = numpy.stack((side, numpy.cross(facing, side)))
        return cls(points, middle, facing, axes, (points - middle) @ axes.T)

    @property
    def length(self) -> float:
        steps = numpy.roll(self.points, -1, axis=0) - self.points
        return float(numpy.linalg.norm(steps, axis=1).sum())

    def seen(self, places: numpy.ndarray) -> numpy.ndarray:
        return (places - self.middle) @ self.axes.T


@dataclass(frozen=True)
class _Patch:
    quads: numpy.ndarray
    # The vertices around it, and where among them it has a corner.
    outline: numpy.ndarray
    corners: numpy.ndarray
    fault: float


@dataclass(frozen=True)
class Inset:
    # The vertices that were there come first, and so do the quads that stay.
    points: numpy.ndarray
    quads: numpy.ndarray
    replaced: numpy.ndarray
    # The new vertices on the line, and the line they are on as many points.
    ring: numpy.ndarray
    line: numpy.ndarray


@dataclass(frozen=True)
class Search:
    # How far from the middle of the line a patch may lie, along two ways across, which vertices
    # stay where they are, and one of `SLACK`.
    aside: numpy.ndarray
    firm: numpy.ndarray
    slack: float


def insets(
    points: numpy.ndarray, quads: numpy.ndarray, line: Line, surface: Walls, search: Search
) -> Iterator[Inset]:
    # Every patch that a loop on the line could replace, the likeliest first.
    loop, found = _Loop.of(line, surface), {}
    for middle in loop.middle + search.aside @ loop.axes:
        for patch in _patches(points, quads, replace(loop, middle=middle)):
            found.setdefault(tuple(patch.quads.tolist()), patch)
    for patch in sorted(found.values(), key=lambda patch: patch.fault):
        made = _inset(points, quads, patch, loop, surface, search.slack, search.firm)
        ring = len(points) + numpy.arange(len(patch.outline))
        yield Inset(*made, patch.quads, ring, loop.points)


def with_loops(
    points: numpy.ndarray, quads: numpy.ndarray, lines: Sequence[Line], surface: Walls
) -> tuple[numpy.ndarray, numpy.ndarray, list[Line]]:
    # Also the lines that found no room. The vertices that stay keep their places in `points`,
    # those no longer used too, and the new ones come after them.
    missed = []
    for line in sorted(lines, key=lambda line: -line.length):
        made = _with_loop(points, quads, _Loop.of(line, surface), surface)
        if made is None:
            missed.append(line)
        else:
            points, quads = made
    return points, quads, missed


def with_mirrored_loops(
    points: numpy.ndarray,
    quads: numpy.ndarray,
    lines: Sequence[Line],
    planes: Sequence[Plane],
    surface: Walls,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # On a mesh that is the same on both sides of every plane, and stays so: a line and its
    # reflections are made together, or not at all.
    for line in lines:
        placed, after, missed = with_loops(points, quads, with_reflections(line, planes), surface)
        if missed:
            continue
        for plane in planes:
            placed = _evened(placed, after, plane)
            if placed is None:
                break
        else:
            points, quads = placed, after
    return points, quads


def _evened(points: numpy.ndarray, quads: numpy.ndarray, plane: Plane) -> numpy.ndarray | None:
    # Every vertex goes half way to the reflection of its twin. None when one has no twin, or the
    # quads are not the same on both sides.
    used = numpy.unique(quads)
    other, tree = reflected(points[used], plane), point_tree(points[used])
    twin = numpy.arange(len(points))
    twin[used] = used[tree.nearest(other)[0]]
    if (twin[twin] != numpy.arange(len(points))).any():
        return None
    if not numpy.array_equal(_sorted_quads(quads), _sorted_quads(twin[quads])):
        return None
    evened = (points + reflected(points[twin], plane)) / 2
    made = numpy.flatnonzero(twin > numpy.arange(len(points)))
    evened[twin[made]] = reflected(evened[made], plane)
    return evened


def _sorted_quads(quads: numpy.ndarray) -> numpy.ndarray:
    quads = numpy.sort(quads, axis=1)
    return quads[numpy.lexsort(quads.T)]


def _with_loop(
    points: numpy.ndarray, quads: numpy.ndarray, loop: _Loop, surface: Walls
) -> tuple[numpy.ndarray, numpy.ndarray] | None:
    best, sharpest = None, SHARPEST
    patches, firm = _patches(points, quads, loop), on_edges(points, quads)
    for patch, slack in itertools.product(patches, SLACK):
        placed, after = _inset(points, quads, patch, loop, surface, slack, firm)
        sharp = sharpest_corner(placed, after, points)
        if sharp > sharpest:
            best, sharpest = (placed, after), sharp
        if sharp > _SHARP:
            break
    return best


def _patches(points: numpy.ndarray, quads: numpy.ndarray, loop: _Loop) -> list[_Patch]:
    # The quads inside the line at one size after another, the best patch first.
    reach = 1.5 * _SCALES[-1] * numpy.linalg.norm(loop.points - loop.middle, axis=1).max()
    corners = points[quads]
    middles = corners.mean(axis=1)
    near = numpy.linalg.norm(middles - loop.middle, axis=1) < reach
    near = numpy.flatnonzero(near)
    near = near[corner_shape(corners[near])[0] @ loop.facing > 0.1]
    places = loop.seen(middles[near])
    valence = numpy.bincount(quad_edges(quads).ravel(), minlength=len(points))
    rim = valence != numpy.bincount(quads.ravel(), minlength=len(points))
    found: dict[frozenset[int], _Patch] = {}
    for scale in _SCALES:
        chosen = frozenset(near[_within(places, scale * loop.flat)].tolist())
        patch = _patch(quads, near, chosen, rim)
        if patch is not None and patch[0] not in found:
            found[patch[0]] = _judged(points, quads, patch, valence, loop)
    return sorted(found.values(), key=lambda patch: patch.fault)


def _patch(
    quads: numpy.ndarray, near: numpy.ndarray, chosen: frozenset[int], rim: numpy.ndarray
) -> tuple[frozenset[int], numpy.ndarray, numpy.ndarray] | None:
    # With the quads that fill the notches of its outline.
    while chosen:
        inside = quads[sorted(chosen)]
        outline = outline_of(inside.tolist())
        if outline is None or not _FEWEST <= len(outline) <= _MOST or rim[outline].any():
            return None
        uses = numpy.bincount(inside.ravel(), minlength=len(rim))[outline]
        notches = numpy.array(outline)[uses > 2]
        if not len(notches):
            return chosen, numpy.array(outline), numpy.flatnonzero(uses == 1)
        filling = near[numpy.isin(quads[near], notches).any(axis=1)]
        if chosen.issuperset(filling.tolist()):
            return None
        chosen = chosen.union(filling.tolist())
    return None


def _judged(
    points: numpy.ndarray,
    quads: numpy.ndarray,
    patch: tuple[frozenset[int], numpy.ndarray, numpy.ndarray],
    valence: numpy.ndarray,
    loop: _Loop,
) -> _Patch:
    names, outline, corners = patch
    chosen = numpy.array(sorted(names))
    shape = loop.seen(points[outline])
    size = numpy.sqrt(_area(shape) / _area(loop.flat))
    away = numpy.log(numpy.linalg.norm(shape, axis=1) / _reach(shape, loop.flat))
    # A corner gets an edge more.
    edges = valence[outline].copy()
    edges[corners] += 1
    inside = numpy.setdiff1d(quads[chosen], outline)
    irregular = numpy.abs(edges - 4).sum() + numpy.abs(valence[inside] - 4).sum()
    fault = 2 * abs(numpy.log(size / _BEST_SCALE)) + _UNLIKE * away.std()
    fault += _COARSE * max(0, _ROUND - len(outline)) + _IRREGULAR * irregular
    fault += _CORNER * abs(len(corners) - 4)
    return _Patch(chosen, outline, corners, float(fault))


def _inset(  # noqa: PLR0913, PLR0917 - one try at one loop
    points: numpy.ndarray,
    quads: numpy.ndarray,
    patch: _Patch,
    loop: _Loop,
    surface: Walls,
    slack: float,
    firm: numpy.ndarray,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    first, count = len(points), len(patch.outline)
    ring = _along(loop, points[patch.outline])
    radius = numpy.linalg.norm(ring - loop.middle, axis=1).mean()
    inner = ring + min(_INNER, loop.length / count / radius) * (loop.middle - ring)
    on_line, on_inner = (first + turn * count + numpy.arange(count) for turn in (0, 1))
    core, middle = _core(points, quads, patch, on_inner)
    rings = [
        numpy.stack((outer, numpy.roll(outer, -1), numpy.roll(within, -1), within), axis=1)
        for outer, within in ((patch.outline, on_line), (on_line, on_inner))
    ]
    after = numpy.concatenate((numpy.delete(quads, patch.quads, axis=0), *rings, core))
    placed = numpy.concatenate((points, ring, inner, middle))
    reach, added = 2 * loop.length / count, placed[first:]
    ahead = numpy.repeat(loop.facing[None], len(added), axis=0)
    placed[first:], ahead = _laid(added, ahead, surface, reach)
    facing = numpy.concatenate((quad_vertex_normals(points, quads), ahead))
    return _eased(placed, after, facing, on_line, firm, loop, surface, slack), after


def _core(
    points: numpy.ndarray, quads: numpy.ndarray, patch: _Patch, ring: numpy.ndarray
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # What goes inside the inner ring, and where its vertices start: the quads that were there, or
    # a filling with fewer irregular vertices.
    old, following = quads[patch.quads], ring[-1] + 1
    inside = numpy.setdiff1d(old, patch.outline)
    valence = numpy.bincount(quad_edges(old).ravel(), minlength=len(points))
    irregular = int((valence[inside] != 4).sum())
    if irregular and len(patch.corners) >= 2 and len(ring) <= _MOST_REFILLED:
        start = patch.corners[0]
        lengths = tuple(numpy.diff([*(patch.corners - start), len(ring)]).tolist())
        way = min(fillings(lengths), key=lambda way: way.irregular, default=None)
        if way is not None and way.irregular < irregular:
            cells, added = filled(lengths, way)
            names = numpy.concatenate((numpy.roll(ring, -start), following + numpy.arange(added)))
            middle = points[patch.outline].mean(axis=0)
            return names[numpy.array(cells)], numpy.repeat(middle[None], added, axis=0)
    names = numpy.full(len(points), -1)
    names[patch.outline] = ring
    names[inside] = following + numpy.arange(len(inside))
    return names[old], points[inside]


def _eased(  # noqa: PLR0913, PLR0917 - the mesh of one try and what holds it
    points: numpy.ndarray,
    quads: numpy.ndarray,
    facing: numpy.ndarray,
    on_line: numpy.ndarray,
    firm: numpy.ndarray,
    loop: _Loop,
    surface: Walls,
    slack: float,
) -> numpy.ndarray:
    # Every vertex goes between its neighbours along the surface: first those inside the line,
    # then also the ones around it, less and less the farther they are.
    edges, first, count = quad_edges(quads), on_line[0], len(points)
    inside = numpy.arange(count) > on_line[-1]
    share, reached = inside.astype(float), numpy.arange(count) >= first
    for ease in _BESIDE:
        beside = reached.copy()
        beside[edges[reached[edges].any(axis=1)]] = True
        share[beside & ~reached] = ease
        reached = beside
    valence = numpy.bincount(edges.ravel(), minlength=count)
    share[valence != numpy.bincount(quads.ravel(), minlength=count)] = 0
    share[firm] = 0
    share[on_line] = slack
    edges = edges[(share[edges] > 0).any(axis=1)]
    start, reach = points.copy(), 2 * loop.length / len(on_line)
    for moving, rounds in ((inside, _ROUNDS), (share > 0, 2 * _ROUNDS)):
        chosen = numpy.flatnonzero(moving)
        free = share[chosen, None]
        for step in range(rounds):
            total = vertex_sum(count, edges.T.ravel(), points[edges[:, ::-1].T.ravel()])
            here, ahead = points[chosen], facing[chosen]
            wanted = free * total[chosen] / valence[chosen, None] + (1 - free) * start[chosen]
            along = wanted - here
            along -= (along * ahead).sum(axis=1)[:, None] * ahead
            points[chosen] = here + _STEP * along
            if step % _LAY_EVERY == _LAY_EVERY - 1:
                points[chosen], facing[chosen] = _laid(points[chosen], ahead, surface, reach)
    return points


def _laid(
    places: numpy.ndarray, facing: numpy.ndarray, surface: Walls, reach: float
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # On the wall that faces the same way, and the way it faces there.
    return surface.nearest(places, facing, reach)[:2]


def on_edges(points: numpy.ndarray, quads: numpy.ndarray) -> numpy.ndarray:
    # The vertices whose quads turn sharply from their mean.
    normals = numpy.repeat(corner_shape(points[quads])[0], 4, axis=0)
    turned = (normals * quad_vertex_normals(points, quads)[quads.ravel()]).sum(axis=1) < _EDGE
    return numpy.unique(quads.ravel()[turned])


def _along(loop: _Loop, outline: numpy.ndarray) -> numpy.ndarray:
    # Evenly along the line, each as near as it can be to the vertex it comes from.
    size = len(loop.points)
    even = numpy.arange(len(outline)) * size / len(outline)
    out, line = unit(outline - loop.middle), unit(loop.points - loop.middle)
    turns = [numpy.rint(even + turn).astype(int) % size for turn in range(size)]
    return loop.points[max(turns, key=lambda places: (line[places] * out).sum())]


def sharpest_corner(points: numpy.ndarray, quads: numpy.ndarray, before: numpy.ndarray) -> float:
    # Among the new quads and those that got sharper: the old ones had their vertices at `before`.
    sines = corner_shape(points[quads])[1].min(axis=1)
    old = numpy.flatnonzero((quads < len(before)).all(axis=1))
    # One that was folded already, anywhere on the mesh, is no fault of the loop.
    was = corner_shape(before[quads[old]])[1].min(axis=1)
    same = was - sines[old] <= _LOST * numpy.abs(was)
    return float(numpy.delete(sines, old[same]).min())


def _area(ring: numpy.ndarray) -> float:
    (x, y), (ahead_x, ahead_y) = ring.T, numpy.roll(ring, -1, axis=0).T
    return 0.5 * abs(float((x * ahead_y - y * ahead_x).sum()))


def _reach(places: numpy.ndarray, ring: numpy.ndarray) -> numpy.ndarray:
    # How far the ring is from its middle on the way to each place.
    angles, wanted = (numpy.arctan2(side[:, 1], side[:, 0]) for side in (ring, places))
    away = numpy.linalg.norm(ring, axis=1)
    order = numpy.argsort(angles)
    return numpy.interp(wanted, angles[order], away[order], period=2 * numpy.pi)


def _within(places: numpy.ndarray, ring: numpy.ndarray) -> numpy.ndarray:
    # Inside when a ray to the right crosses the ring an odd number of times.
    (x, y), (ahead_x, ahead_y) = ring.T, numpy.roll(ring, -1, axis=0).T
    right, height = places[:, 0, None], places[:, 1, None]
    crossing = (y > height) != (ahead_y > height)
    rise = numpy.where(ahead_y == y, 1.0, ahead_y - y)
    return ((right < x + (ahead_x - x) * (height - y) / rise) & crossing).sum(axis=1) % 2 == 1
