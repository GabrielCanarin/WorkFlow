# The borders of a shape as lines, cut at their corners.
from dataclasses import dataclass
from typing import Self

import numpy

from ...services.polylines import Line, lengths_along, placed
from ...services.surface_gaps import border_loops
from ...services.surface_topology import unit

# In quads: over how much of a border on both sides its turn is read. In degrees, what is a corner.
_BESIDE, _CORNER = 0.6, 50.0


@dataclass(frozen=True)
class Hems:
    lines: list[Line]
    # Where a line ends and another one goes on, and the numbers of both.
    corners: numpy.ndarray
    joined: numpy.ndarray

    @classmethod
    def of(cls, points: numpy.ndarray, triangles: numpy.ndarray, quad: float) -> Self:
        lines: list[Line] = []
        joined: list[tuple[int, int]] = []
        for loop in border_loops(triangles):
            cut = _cut_at_corners(points[[*loop, loop[0]]], quad)
            first, count = len(lines), len(cut)
            lines += cut
            if not cut[0].closed:
                joined += [(first + (i - 1) % count, first + i) for i in range(count)]
        corners = [lines[after].points[0] for _, after in joined]
        return cls(
            lines,
            numpy.array(corners).reshape(-1, 3),
            numpy.array(joined, dtype=numpy.int64).reshape(-1, 2),
        )


def _cut_at_corners(ring: numpy.ndarray, quad: float) -> list[Line]:
    along = lengths_along(ring)
    corners, whole = _corners(ring, along, quad), along[-1]
    if not len(corners):
        return [Line(ring, closed=True)]
    # Twice round, so that the last line may run on over the first point.
    twice = numpy.concatenate((along[:-1], along[:-1] + whole))
    lines = []
    for start, end in zip(corners, [*corners[1:], corners[0] + whole], strict=True):
        at = numpy.concatenate(([start], twice[(twice > start) & (twice < end)], [end]))
        lines.append(Line(placed(at % whole, along, ring)))
    return lines


def _corners(ring: numpy.ndarray, along: numpy.ndarray, quad: float) -> numpy.ndarray:
    # How far along the ring each one is: where it turns more than anywhere near.
    at, whole, beside = along[:-1], along[-1], _BESIDE * quad
    if whole < 4 * beside:
        return numpy.zeros(0)
    before, here, after = (placed((at + off) % whole, along, ring) for off in (-beside, 0, beside))
    ahead = (unit(here - before) * unit(after - here)).sum(axis=1)
    order = numpy.argsort(ahead, kind="stable")
    found = numpy.zeros(0)
    for place in at[order[ahead[order] < numpy.cos(numpy.radians(_CORNER))]]:
        off = numpy.abs(place - found)
        if (numpy.minimum(off, whole - off) > beside).all():
            found = numpy.append(found, place)
    return numpy.sort(found)
