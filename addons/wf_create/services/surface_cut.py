# Cuts a surface exactly along lines that lie on it: the triangles under a line are cut in two, and
# each side gets vertices of its own there.
from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace
from typing import Self

import numpy

from .polylines import Line, point_tree, resampled, tangents
from .surface_split import Sides, split
from .surface_topology import (
    Surface,
    connected_labels,
    cross,
    triangle_tree,
    unit,
    vertex_sum,
)

# The edges under a line are at most this share of its length, and there are so many places of it
# over each one.
_FINE, _PLACES = 1 / 48, 4
_ROUNDS = 24
# A vertex is not left closer to a line than this share of its edge, which would make a sliver.
_ROOM = 0.02


@dataclass(frozen=True)
class Opened:
    # The surface with the sides of every cut apart.
    points: numpy.ndarray
    triangles: numpy.ndarray
    # Which vertices were one before. The edges of the cuts are between those, each with the number
    # of its line.
    same: numpy.ndarray
    seams: numpy.ndarray
    lines: numpy.ndarray

    def without(self, some: numpy.ndarray) -> Self:
        # Whole again at some of the edges of the cuts.
        before = int((self.same == numpy.arange(len(self.same))).sum())
        scored = _Scored(self.points[:before], self.same[self.triangles], self.seams, self.lines)
        return _opened(scored.only(~some))


@dataclass(frozen=True)
class _Scored:
    # The edges along the lines, as pairs of vertices with the number of the line.
    points: numpy.ndarray
    triangles: numpy.ndarray
    seams: numpy.ndarray
    lines: numpy.ndarray

    @classmethod
    def plain(cls, points: numpy.ndarray, triangles: numpy.ndarray) -> Self:
        nothing = numpy.zeros(0, dtype=numpy.int64)
        return cls(points, triangles, nothing.reshape(0, 2), nothing)

    def only(self, kept: numpy.ndarray) -> Self:
        return replace(self, seams=self.seams[kept], lines=self.lines[kept])


@dataclass(frozen=True)
class _Trace:
    # A line over some of the triangles: its places, and at each one the way to its left.
    places: numpy.ndarray
    left: numpy.ndarray
    spacing: float
    near: numpy.ndarray


def cut_along(
    points: numpy.ndarray,
    triangles: numpy.ndarray,
    lines: Sequence[Line],
    around: Collection[int] = (),
) -> Opened:
    # A line that does not go all the way round, or from edge to edge, leaves no cut. around: the
    # numbers of the lines drawn around a place, where the lines before them stop. Those have that
    # place on their left.
    scored = _Scored.plain(points, triangles.astype(numpy.int64))
    walls, outlines = triangle_tree(points, triangles), []
    for number, drawn in enumerate(lines):
        line = Line(walls.nearest(drawn.points)[0], drawn.closed)
        scored = _with_line(_fine_along(scored, line), line, number)
        if number not in around:
            continue
        # Over the ring of a handle two of them cut something out together, and one alone nothing.
        outlines.append(number)
        inside = _inside(scored, outlines, line)
        if inside is not None:
            scored = scored.only(numpy.isin(scored.lines, outlines) | ~inside)
            outlines = []
    return _opened(scored)


def _fine_along(scored: _Scored, line: Line) -> _Scored:
    longest = _FINE * line.length
    places = resampled(line, longest / _PLACES).points
    for _ in range(_ROUNDS):
        points, triangles = scored.points, scored.triangles
        under = _under(points, triangles, places, longest / _PLACES)
        lengths = _lengths(points, triangles[under])
        coarse = lengths.max(axis=1) > longest
        if not coarse.any():
            break
        ends = numpy.stack((triangles, numpy.roll(triangles, -1, axis=1)), axis=2)
        longest_ends = ends[under[coarse], lengths[coarse].argmax(axis=1)]
        near = _around(triangles, longest_ends.ravel(), len(points))
        sides = Sides.named(triangles[near], len(points))
        cut = numpy.isin(_names(sides.ends, len(points)), _names(longest_ends, len(points)))
        scored = _split(scored, near, sides, cut, points[sides.ends[cut]].mean(axis=1))
    return scored


def _with_line(scored: _Scored, line: Line, number: int) -> _Scored:
    points, triangles = scored.points, scored.triangles
    trace = _trace(points, triangles, line)
    near = trace.near
    while True:
        sides = Sides.named(triangles[near], len(points))
        crossed, places = _crossed(points, sides.ends, trace)
        rim = numpy.bincount(sides.of.ravel(), minlength=len(sides.ends)) == 1
        wider = _around(triangles, sides.ends[crossed & rim].ravel(), len(points)) | near
        if (wider == near).all():
            break
        near = wider
    with_cut = _split(scored, near, sides, crossed, places[crossed])
    through = crossed[sides.of]
    passing = through.sum(axis=1) == 2
    middle = numpy.cumsum(crossed) - 1 + len(points)
    seam = middle[sides.of[passing][through[passing]].reshape(-1, 2)]
    if not _goes_through(seam, middle[crossed & rim]):
        return with_cut
    return _Scored(
        with_cut.points,
        with_cut.triangles,
        numpy.concatenate((with_cut.seams, seam)),
        numpy.append(with_cut.lines, numpy.full(len(seam), number)),
    )


def _inside(scored: _Scored, outlines: Sequence[int], line: Line) -> numpy.ndarray | None:
    # Which edges of the cuts are in the place to the left of the last outline, whose line it is.
    # None where the outlines cut nothing out.
    surface, count = Surface.of(scored.points, scored.triangles), len(scored.points)
    edges, seams = surface.edges, _names(scored.seams, count)
    names = _names(edges.pairs, count)
    barred = numpy.isin(names, seams[numpy.isin(scored.lines, outlines)])
    side = connected_labels(len(scored.triangles), edges.left[~barred], edges.right[~barred])
    last = numpy.flatnonzero(numpy.isin(names, seams[scored.lines == outlines[-1]]))
    left, right = edges.left[last], edges.right[last]
    if (side[left] == side[right]).all():
        return None
    middles = scored.points[edges.pairs[last]].mean(axis=1)
    ahead = tangents(line)[point_tree(line.points).nearest(middles)[0]]
    beside = scored.points[scored.triangles[left]].mean(axis=1) - middles
    on_left = (cross(surface.normals[left], ahead) * beside).sum(axis=1) > 0
    within = side == numpy.bincount(side[numpy.where(on_left, left, right)]).argmax()
    return numpy.isin(seams, names[within[edges.left] & within[edges.right] & ~barred])


def _trace(points: numpy.ndarray, triangles: numpy.ndarray, line: Line) -> _Trace:
    longest = _FINE * line.length
    under = _under(points, triangles, resampled(line, longest).points, longest)
    edge = float(numpy.median(_lengths(points, triangles[under]))) if len(under) else longest
    spacing = min(edge, longest) / _PLACES
    fine = _past_its_ends(resampled(line, spacing), 2 * _PLACES)
    under = _under(points, triangles, fine.points, edge)
    near = _around(triangles, triangles[under].ravel(), len(points))
    surface = Surface.of(points, triangles[near])
    weighed = numpy.repeat(surface.normals * surface.areas[:, None], 3, axis=0)
    facing = vertex_sum(len(points), surface.triangles.ravel(), weighed)
    hit = triangle_tree(points, surface.triangles).nearest(fine.points)[2]
    up = unit(unit(facing)[surface.triangles[hit]].sum(axis=1))
    return _Trace(fine.points, unit(cross(up, tangents(fine))), spacing, near)


def _past_its_ends(line: Line, steps: int) -> Line:
    # A line from edge to edge may end just short of them.
    if line.closed:
        return line
    points, count = line.points, numpy.arange(1, steps + 1)[:, None]
    before = points[0] + count[::-1] * (points[0] - points[1])
    after = points[-1] + count * (points[-1] - points[-2])
    return Line(numpy.concatenate((before, points, after)))


def _crossed(
    points: numpy.ndarray, ends: numpy.ndarray, trace: _Trace
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Which edges the line crosses, and where.
    used, own = numpy.unique(ends, return_inverse=True)
    places = point_tree(trace.places)
    nearest = places.nearest(points[used])[0]
    away = ((points[used] - trace.places[nearest]) * trace.left[nearest]).sum(axis=1)
    first, second = away[own.reshape(-1, 2)].T
    crossed = (first < 0) != (second < 0)
    share = numpy.zeros(len(ends))
    share[crossed] = first[crossed] / (first[crossed] - second[crossed])
    share = numpy.clip(share, _ROOM, 1 - _ROOM)[:, None]
    found = points[ends[:, 0]] * (1 - share) + points[ends[:, 1]] * share
    # Halfway between two stretches of the line the sides swap too, far from both.
    crossed[crossed] = places.nearest(found[crossed])[1] <= 2 * trace.spacing
    return crossed, found


def _split(
    scored: _Scored,
    near: numpy.ndarray,
    sides: Sides,
    cut: numpy.ndarray,
    places: numpy.ndarray,
) -> _Scored:
    # `near`: the triangles with the sides, where no side on the rim of them is cut.
    points, pieces = split(scored.points, scored.triangles[near], sides, cut)
    count = len(scored.points)
    points[count:] = places
    triangles = numpy.concatenate((scored.triangles[~near], pieces))
    # A cut that is crossed by another one goes on through the new vertex.
    names, halved = _names(sides.ends[cut], count), _names(scored.seams, count)
    at = numpy.minimum(numpy.searchsorted(names, halved), max(len(names) - 1, 0))
    met = names[at] == halved if len(names) else numpy.zeros(len(halved), dtype=bool)
    middle, (first, second) = count + at[met], scored.seams[met].T
    halves = numpy.stack((first, middle, middle, second), axis=1).reshape(-1, 2)
    return _Scored(
        points,
        triangles,
        numpy.concatenate((scored.seams[~met], halves)),
        numpy.concatenate((scored.lines[~met], numpy.repeat(scored.lines[met], 2))),
    )


def _goes_through(seam: numpy.ndarray, border: numpy.ndarray) -> bool:
    # All the way round, or from one edge of the surface to another.
    vertices, uses = numpy.unique(seam, return_counts=True)
    return len(seam) > 0 and bool(
        (uses <= 2).all() and numpy.isin(vertices[uses == 1], border).all()
    )


def _opened(scored: _Scored) -> Opened:
    points, triangles, seams = scored.points, scored.triangles.copy(), scored.seams
    same = numpy.arange(len(points))
    if not len(seams):
        return Opened(points, triangles, same, seams, scored.lines)
    on_seam = numpy.zeros(len(points), dtype=bool)
    on_seam[seams] = True
    around = numpy.flatnonzero(on_seam[triangles].any(axis=1))
    own = triangles[around]
    # Corners of triangles that meet at an edge which is no cut are of one side.
    edges = Surface.of(points, own).edges
    joined = ~numpy.isin(_names(edges.pairs, len(points)), _names(seams, len(points)))
    left, right = 3 * edges.left[joined], 3 * edges.right[joined]
    here, there = edges.left_corner[joined], edges.right_corner[joined]
    ahead, back = (here + 1) % 3, (there + 1) % 3
    label = connected_labels(
        own.size,
        numpy.concatenate((left + here, left + ahead)),
        numpy.concatenate((right + back, right + there)),
    )
    corners = own.ravel()
    sides = numpy.unique(numpy.stack((corners, label), axis=1)[on_seam[corners]], axis=0)
    another = numpy.flatnonzero(sides[1:, 0] == sides[:-1, 0]) + 1
    renamed = numpy.arange(own.size)
    renamed[:] = -1
    renamed[sides[another, 1]] = len(points) + numpy.arange(len(another))
    corners = numpy.where(renamed[label] >= 0, renamed[label], corners)
    triangles[around] = corners.reshape(-1, 3)
    twins = sides[another, 0]
    return Opened(
        numpy.concatenate((points, points[twins])),
        triangles,
        numpy.concatenate((same, twins)),
        seams,
        scored.lines,
    )


def _under(
    points: numpy.ndarray, triangles: numpy.ndarray, places: numpy.ndarray, room: float
) -> numpy.ndarray:
    # The triangles the places lie on.
    low, high = places.min(axis=0) - room, places.max(axis=0) + room
    # One bit for each side of the box around them: a triangle beyond one of them is beside it.
    beyond = numpy.packbits(numpy.concatenate((points < low, points > high), axis=1), axis=1)[:, 0]
    first, second, third = triangles.T
    some = numpy.flatnonzero(beyond[first] & beyond[second] & beyond[third] == 0)
    if not len(some):
        return some
    hit = triangle_tree(points, triangles[some]).nearest(places)
    return some[numpy.unique(hit[2][hit[3] <= room])]


def _around(triangles: numpy.ndarray, vertices: numpy.ndarray, count: int) -> numpy.ndarray:
    chosen = numpy.zeros(count, dtype=bool)
    chosen[vertices] = True
    first, second, third = triangles.T
    return chosen[first] | chosen[second] | chosen[third]


def _lengths(points: numpy.ndarray, triangles: numpy.ndarray) -> numpy.ndarray:
    corners = points[triangles]
    return numpy.linalg.norm(corners - numpy.roll(corners, -1, axis=1), axis=2)


def _names(pairs: numpy.ndarray, count: int) -> numpy.ndarray:
    return pairs.min(axis=1, initial=count) * count + pairs.max(axis=1, initial=0)
