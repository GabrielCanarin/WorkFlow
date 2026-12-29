# The stretches of the lines of a shape that may lead its rows, and what each of them is worth.
from dataclasses import dataclass

import numpy

from ...core.mirror import Plane
from ...services.polylines import Line, reflected, smoothed
from ...services.surface_topology import Walls
from .stretches import STEP, bridged, longest, opened, stretches, ways_of
from .tracks import Track

# In quads: the shortest strong stretch of a line.
SHORTEST = 3
# A weak place of fewer points inside a strong line does not cut it.
_WEAK_PLACE = 8
# A longer stretch is worth more, up to so many quads. One of a crest is worth more by this.
_LONG, _CREST = 20, 1.6
# In quads: how long a ring that leads is, and a small one.
_RING_LENGTH, _SMALL_LENGTH = (8, 40), (8, 20)
# In degrees and as a share: how strong most of a ring is.
_RING_STRENGTH, _MOST = 10, 0.8
# As shares: how much of a small ring both sides have, how much nearer to its middle than the rest
# a place of a round line may be, and the gap in it.
_ON_BOTH, _ROUND, _GAP = 0.7, 0.3, 0.3
# In quads: the gap a small ring may have however short it is.
_SMALL_GAP = 2.5
_SMALL_ROUNDS = 14
# Rings go before all other lines, those of a crest before the others and small ones before all.
_RING_WORTH, _CREST_WORTH, _SMALL_WORTH = 1e3, 100, 2e3
# In quads: how far past the middle a line is still on its half, what it spans there at least and
# how near an end is laid on the middle.
_PAST, _SPAN, _TO_MIDDLE = 0.02, 1.5, 0.5
_FEWEST_POINTS = 8
# In quads, as a share and as a cosine: what lies so near to the middle, for the most part, and
# keeps so straight along it.
_NEAR_MIDDLE, _MOSTLY, _ACROSS = 1.2, 0.6, 0.5
_AT_MIDDLE = 1.0


@dataclass(frozen=True)
class Piece:
    worth: float
    # A closed one does not repeat its first point.
    points: numpy.ndarray
    closed: bool

    def line(self) -> Line:
        points = self.points.astype(float)
        if self.closed:
            points = numpy.concatenate((points, points[:1]))
        return Line(points, self.closed)

    def reflected(self, plane: Plane) -> "Piece":
        return Piece(self.worth, _reflected(self.points, plane)[::-1], self.closed)


def strong_pieces(track: Track, strength: numpy.ndarray, chosen: numpy.ndarray) -> list[Piece]:
    chosen = bridged(chosen, _WEAK_PLACE)
    pieces = []
    for start, end in stretches(chosen):
        length = (end - start) * STEP
        if length >= SHORTEST:
            worth = numpy.median(strength[start:end]) * min(length, _LONG) ** 0.5
            points, closed = track.points[start:end], track.closed and bool(chosen.all())
            pieces.append(Piece(_CREST * worth if track.crest else worth, points, closed))
    return pieces


def ring(track: Track, strength: numpy.ndarray) -> Piece | None:
    # The whole line, when it is a ring that is strong nearly all round.
    length = len(track.points) * STEP
    strong = (strength > _RING_STRENGTH).mean() > _MOST
    if track.closed and _RING_LENGTH[0] <= length < _RING_LENGTH[1] and strong and _round(track):
        worth = _RING_WORTH + numpy.median(strength) + _CREST_WORTH * track.crest
        return Piece(worth, track.points, True)
    return None


def small_ring(track: Track, both: numpy.ndarray, walls: Walls, quad: float) -> Piece | None:
    # A small round line that is there on both sides is a ring for certain, however shallow, and one
    # left open by a little is closed.
    points, length = track.points, len(track.points) * STEP
    if both.mean() <= _ON_BOTH or not _SMALL_LENGTH[0] <= length < _SMALL_LENGTH[1]:
        return None
    gap = 0.0 if track.closed else numpy.linalg.norm(points[0] - points[-1])
    if not _round(track) or gap >= max(_SMALL_GAP * quad, _GAP * length * quad):
        return None
    if not track.closed:
        steps = max(1, int(gap / (STEP * quad)))
        share = numpy.linspace(0, 1, steps + 1)[1:-1, None]
        points = numpy.concatenate((points, points[-1] * (1 - share) + points[0] * share))
        points = walls.nearest(points)[0]
    closed = Line(numpy.concatenate((points, points[:1])), True)
    return Piece(_SMALL_WORTH + length, smoothed(closed, _SMALL_ROUNDS).points[:-1], True)


def _round(track: Track) -> bool:
    away = numpy.linalg.norm(track.points - track.points.mean(axis=0), axis=1)
    return bool(away.min() > _ROUND * away.max())


def on_one_half(piece: Piece, plane: Plane, quad: float) -> list[Piece]:
    # What the piece and its reflection have on the upper side of the plane.
    halves = _above(piece, plane, quad)
    other_way = Piece(piece.worth, _reflected(piece.points, plane), piece.closed)
    return halves + _above(other_way, plane, quad)


def _above(piece: Piece, plane: Plane, quad: float) -> list[Piece]:
    points = piece.points
    inside = points[:, 0] >= plane.place - _PAST * quad
    if piece.closed:
        if inside.all():
            return [piece]
        points, inside = opened(points, inside)
    parts = []
    for start, end in stretches(inside):
        part = points[start:end].copy()
        if len(part) >= _FEWEST_POINTS and numpy.ptp(part, axis=0).max() > _SPAN * quad:
            for tip in (0, -1):
                if abs(part[tip, 0] - plane.place) < _TO_MIDDLE * quad:
                    part[tip, 0] = plane.place
            parts.append(Piece(piece.worth, part, False))
    return parts


def off_middle(piece: Piece, plane: Plane, quad: float) -> Piece | None:
    # The longest part that does not run along the middle: there is a row there already.
    away = numpy.abs(piece.points[:, 0] - plane.place)
    across = numpy.abs(ways_of(piece.points, piece.closed)[:, 0])
    if numpy.mean(away < _NEAR_MIDDLE * quad) > _MOSTLY and across.mean() < _ACROSS:
        return None
    if piece.closed:
        return piece
    runs = stretches((away >= _AT_MIDDLE * quad) | (across >= _ACROSS))
    if not runs:
        return None
    start, end = longest(runs)
    return Piece(piece.worth, piece.points[start:end], False)


def _reflected(points: numpy.ndarray, plane: Plane) -> numpy.ndarray:
    return reflected(points.astype(float), plane)
