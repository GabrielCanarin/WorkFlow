# What the engine leaves out when it traces the flow. It drops a strip that the held edges close in
# without a way across, and the new mesh would have a hole there: letting go of those edges joins
# the strip to what is around it. What is still open at the end is filled.
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Self

import numpy

from .polylines import Spots, length_of, point_tree
from .surface_topology import Surface, connected_labels

# Tracing moves an edge by less than this share of the mean one.
_NEAR = 0.5
# Tracing again takes as long as the first time, so the held edges must run along this share of the
# gaps: other gaps come from elsewhere and would open again.
_AT_FAULT = 0.5
# A gap with so much of it beside a border, and as long as so much of that one, is the border.
_MOST, _WHOLE = 0.5, 0.6
# Around the smallest gap a quad fits in.
_FEWEST = 4


def released_sides(surface: Surface, sharp: numpy.ndarray, traced: Surface) -> numpy.ndarray:
    # Each row is a side of an edge, as in `Flow.sharp`. The ones around a gap are not returned.
    near = _NEAR * float(numpy.linalg.norm(_sides(surface, surface.edges.pairs), axis=1).mean())
    around = _middles(traced, traced.edges.border)
    if len(surface.edges.border):
        border = point_tree(_middles(surface, surface.edges.border))
        around = around[border.nearest(around)[1] > near]
    if not len(around):
        return sharp
    gaps = point_tree(around)
    convex, faces, corners = sharp.T
    ends = numpy.stack(
        (surface.triangles[faces, corners], surface.triangles[faces, (corners + 1) % 3]), axis=1
    )
    middles = _middles(surface, ends)
    held = gaps.nearest(middles)[1] <= near
    edges = len(numpy.unique(numpy.sort(ends[held], axis=1), axis=0))
    if edges < _AT_FAULT * len(around):
        return sharp
    # Of the two corners of a step the one that stands out shows the most, so it goes last.
    hollow = held & (convex == 0)
    return sharp[~(hollow if hollow.any() else held)]


def _sides(surface: Surface, ends: numpy.ndarray) -> numpy.ndarray:
    return surface.points[ends[:, 1]] - surface.points[ends[:, 0]]


def _middles(surface: Surface, ends: numpy.ndarray) -> numpy.ndarray:
    return surface.points[ends].mean(axis=1)


@dataclass(frozen=True)
class _Borders:
    # The middle of every edge of them, and how long the whole border is that it is of.
    middles: Spots
    lengths: numpy.ndarray

    @classmethod
    def of(cls, surface: Surface) -> Self:
        ends = surface.edges.border
        border = connected_labels(len(surface.points), *ends.T)[ends[:, 0]]
        sides = numpy.linalg.norm(_sides(surface, ends), axis=1)
        lengths = numpy.bincount(border, sides, len(surface.points))[border]
        return cls(point_tree(_middles(surface, ends)), lengths)

    def along(self, loop: numpy.ndarray, near: float) -> bool:
        # Whether the quads end there because the surface does.
        if not len(self.lengths):
            return False
        nearest, away = self.middles.nearest(loop)
        beside = away < near
        if beside.all() or beside.mean() < _MOST:
            return bool(beside.all())
        # The corners of a border may come out rounded.
        around = length_of(numpy.concatenate((loop, loop[:1])))
        return bool(around > _WHOLE * self.lengths[nearest[beside]].max())


def filled(
    points: numpy.ndarray, quads: numpy.ndarray, surface: Surface
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The quads laid on the surface, with the gaps closed that the surface does not have.
    starts, ends = quads.ravel(), numpy.roll(quads, -1, axis=1).ravel()
    lengths = numpy.linalg.norm(points[ends] - points[starts], axis=1)
    open_sides = ~numpy.isin(ends * len(points) + starts, starts * len(points) + ends)
    near = float(numpy.median(lengths))
    borders = _Borders.of(surface)
    pieces, faces = [points], [quads]
    # A side of the quad that would go there runs the other way.
    for loop in _loops(ends[open_sides], starts[open_sides]):
        if borders.along(points[loop], near) or len(loop) < _FEWEST or len(loop) % 2:
            continue
        inside, patch = _patch(points, numpy.array(loop), sum(map(len, pieces)))
        # As large as the mesh itself, it is the outside of a sheet.
        if len(patch) >= len(quads):
            continue
        pieces.append(inside)
        faces.append(patch)
    return numpy.concatenate(pieces), numpy.concatenate(faces)


def border_loops(faces: numpy.ndarray) -> list[list[int]]:
    # Around every gap, so that a face that goes there runs the same way.
    starts, ends = faces.ravel(), numpy.roll(faces, -1, axis=1).ravel()
    count = int(faces.max(initial=-1)) + 1
    open_sides = ~numpy.isin(ends * count + starts, starts * count + ends)
    return list(_loops(ends[open_sides], starts[open_sides]))


def _loops(starts: numpy.ndarray, ends: numpy.ndarray) -> Iterator[list[int]]:
    following: dict[int, list[int]] = {}
    for start, end in zip(starts.tolist(), ends.tolist(), strict=True):
        following.setdefault(start, []).append(end)
    for start in following:
        trail, place = [start], {start: 0}
        while following.get(trail[-1]):
            here = following[trail[-1]].pop()
            if here not in place:
                place[here] = len(trail)
                trail.append(here)
                continue
            # Two gaps may share a corner.
            loop = trail[place[here] :]
            yield loop
            for vertex in loop[1:]:
                del place[vertex]
            del trail[place[here] + 1 :]


def _patch(
    points: numpy.ndarray, loop: numpy.ndarray, count: int
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # A grid between four stretches of the loop. The new vertices are numbered from `count`.
    across = len(loop) // 4
    along = len(loop) // 2 - across
    grid = numpy.empty((along + 1, across + 1), dtype=loop.dtype)
    grid[0], grid[:, -1] = loop[: across + 1], loop[across : across + along + 1]
    grid[-1] = loop[across + along : 2 * across + along + 1][::-1]
    grid[1:, 0] = loop[2 * across + along :][::-1]
    grid[1:-1, 1:-1] = count + numpy.arange((along - 1) * (across - 1)).reshape(
        along - 1, across - 1
    )

    up = numpy.linspace(0, 1, along + 1)[1:-1, None, None]
    aside = numpy.linspace(0, 1, across + 1)[None, 1:-1, None]
    low, high = points[grid[0, 1:-1]][None], points[grid[-1, 1:-1]][None]
    left, right = points[grid[1:-1, 0]][:, None], points[grid[1:-1, -1]][:, None]
    a, b, c, d = points[grid[[0, 0, -1, -1], [0, -1, 0, -1]]]
    inside = (1 - up) * low + up * high + (1 - aside) * left + aside * right
    inside -= (1 - up) * ((1 - aside) * a + aside * b) + up * ((1 - aside) * c + aside * d)
    corners = (grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1])
    return inside.reshape(-1, 3), numpy.stack(corners, axis=-1).reshape(-1, 4)
