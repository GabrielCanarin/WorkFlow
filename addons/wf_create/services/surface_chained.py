# Joins the pieces of a corner into one line: where one ends another often goes on beside it, or
# after a gap that the wear of the surface left.
from collections.abc import Sequence

import numpy

from .polylines import Line, resampled
from .surface_topology import unit

# In quads: how closely a line is sampled, how far beside its end another may go on, how far ahead
# of it, and how much of the other has to be left.
_STEP, _BESIDE, _AHEAD, _LEFT = 0.35, 1.7, 7.0, 2.8
# How far from it a piece is not even looked at.
_REACH = 1.01 * _AHEAD
# Over so many quads the way of an end is read, and as cosines how much the next one runs that way
# and lies that way.
_WAY, _ALIKE, _FACING = 2.1, 0.6, 0.7


# The least and the most of each piece along the axes, by its number.
Boxes = tuple[numpy.ndarray, numpy.ndarray]


def chained(lines: Sequence[Line], quad: float) -> list[Line]:
    # The most important first, as they are given. No piece is in two of them.
    left = {
        number: resampled(line, _STEP * quad).points
        for number, line in enumerate(lines)
        if not line.closed
    }
    low, high = numpy.full((len(lines), 3), numpy.inf), numpy.full((len(lines), 3), -numpy.inf)
    for number, piece in left.items():
        low[number], high[number] = piece.min(axis=0), piece.max(axis=0)
    found = []
    for number, line in enumerate(lines):
        if line.closed:
            found.append(line)
        elif number in left:
            found.append(_whole(left.pop(number), left, (low, high), quad))
    return found


def _whole(chain: numpy.ndarray, left: dict[int, numpy.ndarray], boxes: Boxes, quad: float) -> Line:
    # On from its end and then from its start. What it takes is not left for the others.
    for _ in range(2):
        while (onward := _onward(chain, left, boxes, quad)) is not None:
            other, spot = onward
            if other is None:
                return Line(numpy.concatenate((chain[spot:], chain[spot : spot + 1])), True)
            piece = left.pop(other)
            chain = numpy.concatenate((chain, piece[spot:] if spot >= 0 else piece[spot::-1]))
        chain = chain[::-1]
    return Line(chain)


def _onward(
    chain: numpy.ndarray, left: dict[int, numpy.ndarray], boxes: Boxes, quad: float
) -> tuple[int | None, int] | None:
    # The piece that goes on from the end of the chain and where, counted from its end when it runs
    # the other way. None instead of a piece is the start of the chain itself, which may lie behind
    # its end: the two run beside each other for a while.
    tip, way = chain[-1], _ways(chain[::-1])[0] * -1
    found = []
    if len(chain) > 4 * _AHEAD / _STEP:
        found.append((*_nearest(chain[: len(chain) // 3], tip, way, quad), None, 1))
    # Most of the pieces are nowhere near.
    apart = numpy.maximum(numpy.maximum(boxes[0] - tip, tip - boxes[1]), 0)
    beside = ((apart * apart).sum(axis=1) < (_REACH * quad) ** 2).tolist()
    for number, piece in left.items():
        if not beside[number]:
            continue
        found.append((*_nearest(piece, tip, way, quad), number, 1))
        found.append((*_nearest(piece[::-1], tip, way, quad), number, -1))
    away, spot, number, turn = min(found, key=lambda one: one[0], default=(numpy.inf, 0, None, 1))
    if away == numpy.inf:
        return None
    return number, spot if turn > 0 else -1 - spot


def _nearest(
    piece: numpy.ndarray, tip: numpy.ndarray, way: numpy.ndarray, quad: float
) -> tuple[float, int]:
    # Where the piece is nearest to the tip among the places from which it could go on, and how far.
    gaps = piece - tip
    ahead, away = gaps @ way, numpy.linalg.norm(gaps, axis=1)
    fits = (_ways(piece) @ way > _ALIKE) & (ahead >= 0) & (away < _AHEAD * quad)
    fits &= (away < _BESIDE * quad) | (ahead > _FACING * away)
    fits[max(0, len(piece) - int(_LEFT / _STEP)) :] = False
    away = numpy.where(fits, away, numpy.inf)
    spot = int(away.argmin())
    return float(away[spot]), spot


def _ways(points: numpy.ndarray) -> numpy.ndarray:
    # The way on from each point, read over the next few.
    count = len(points)
    ahead = numpy.minimum(numpy.arange(count) + max(1, int(_WAY / _STEP)), count - 1)
    return unit(points[ahead] - points)
