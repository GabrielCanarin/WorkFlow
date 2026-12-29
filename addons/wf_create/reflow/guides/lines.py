# The few strong lines that lead the rows of a shape: rings first, then what the surface turns
# across the most. No two run beside each other. Where both sides are alike they get the same lines.
from dataclasses import dataclass

import numpy

from ...core.mirror import Plane
from ...services.polylines import Line, resampled, smoothed
from ..measure import quad_side
from ..shape import Surface
from . import pieces, tracks
from .crests import crest_lines
from .level_rings import level_rings
from .pieces import Piece
from .strength import Strength
from .stretches import STEP, evened_along, stretches
from .taken import Taken
from .tracks import Track, parts_where, seen_on_both, tracks_on


@dataclass(frozen=True)
class _Choice:
    # In degrees: how strong a line has to be.
    least: float
    # In quads: how far lines stay from each other and how long they are at least.
    room: float
    shortest: float
    # Whether small round lines that both sides have are rings, however shallow.
    small_rings: bool


_PLAIN = _Choice(least=22, room=1.8, shortest=5, small_rings=False)
# A shape rich in lines (plates, folds, straps) is led by weaker ones too, by its crests and by
# rings round its limbs.
_RICH = _Choice(least=14, room=1.6, shortest=4, small_rings=True)
# It is rich when its strong corner lines, in quads, are more than this share of all quads.
_RICH_SHARE = 0.15
# A closed line of fewer points has no way it runs.
_CLOSED_LINE = 8
# In quads: what is nearer to a place without a counterpart belongs to its own side.
_OWN_SIDE = 1.0
# In degrees: a line that is there on both sides counts so much more than one that is not.
_BOTH = 8
# The lines one side has for itself may be so much nearer to others and so much shorter.
_OWN_ROOM, _OWN_LENGTH = 0.9, 0.7


def few_lines(surface: Surface, count: int, smooth: bool) -> list[Line]:
    # Nothing where no line is strong enough. Nor, when only a smooth shape is to get lines, where
    # it is rich in them: all of them lead then.
    points, triangles, plane = surface.points, surface.triangles, surface.mirror
    quad = quad_side(points, triangles, count)
    strength = Strength(points, triangles, quad)
    found = tracks_on(strength.walls, surface.corners, quad, crest=False)
    if plane is None or _strong_length(surface.corners, strength) / count <= _RICH_SHARE:
        kept = _leading(found, _alike(found, surface, quad), strength, plane, _PLAIN)
        return [piece.line() for piece in kept]
    if smooth:
        return []
    crests = crest_lines(points, triangles, quad, _RICH.shortest)
    lines = [Line(crest.points, crest.closed) for crest in crests]
    found = tracks_on(strength.walls, lines, quad, crest=True) + found
    alike = _alike(found, surface, quad)
    kept = _leading(found, alike, strength, plane, _RICH)
    if not kept:
        return []
    kept += _of_one_side(found, alike, strength, kept)
    taken = Taken([piece.points for piece in kept])
    kept += level_rings(points, triangles, quad, taken, plane)
    return [piece.line() for piece in kept]


def _strong_length(lines: list[Line], strength: Strength) -> int:
    # Of the corner lines together, in quads.
    strong = 0
    for line in lines:
        if line.length >= tracks.SHORTEST * strength.quad:
            points = smoothed(resampled(line, strength.quad), 3).points
            closed = line.closed and len(points) > _CLOSED_LINE
            strong += int((strength.along(points, closed) > _PLAIN.least).sum())
    return strong


def _alike(found: list[Track], surface: Surface, quad: float) -> list[numpy.ndarray]:
    # Where each track has a counterpart on the other side, or none is looked for.
    if surface.mirror is None or not surface.unlike.any():
        return [numpy.ones(len(track.points), dtype=bool) for track in found]
    unlike = Taken([surface.points[surface.unlike]])
    return [unlike.free(track.points, _OWN_SIDE * quad) for track in found]


def _strong_along(track: Track, strength: Strength) -> numpy.ndarray:
    return evened_along(strength.along(track.points, track.closed), track.closed)


def _leading(
    found: list[Track],
    alike: list[numpy.ndarray],
    strength: Strength,
    plane: Plane | None,
    choice: _Choice,
) -> list[Piece]:
    # The strongest pieces of what both sides have, on both of them.
    quad = strength.quad
    shared = [
        part for track, same in zip(found, alike, strict=True) for part in parts_where(track, same)
    ]
    if not shared:
        return []
    if plane is None:
        candidates = [
            piece
            for track in shared
            for piece in _pieces_of(track, _strong_along(track, strength), choice)
        ]
        return _kept_apart(candidates, plane, choice, quad)
    candidates = []
    for track, both in zip(shared, seen_on_both(shared, plane, quad), strict=True):
        strong = _strong_along(track, strength)
        strong = strong + _BOTH * evened_along(both.astype(float), track.closed) - _BOTH / 2
        small = choice.small_rings and pieces.small_ring(track, both, strength.walls, quad)
        for piece in [small] if small else _pieces_of(track, strong, choice):
            candidates += pieces.on_one_half(piece, plane, quad)
    kept = _kept_apart(candidates, plane, choice, quad)
    return kept + [piece.reflected(plane) for piece in kept]


def _pieces_of(track: Track, strong: numpy.ndarray, choice: _Choice) -> list[Piece]:
    whole = pieces.ring(track, strong)
    return [whole] if whole else pieces.strong_pieces(track, strong, strong > choice.least)


def _kept_apart(
    candidates: list[Piece], plane: Plane | None, choice: _Choice, quad: float
) -> list[Piece]:
    kept: list[Piece] = []
    taken = Taken()
    for candidate in sorted(candidates, key=lambda piece: -piece.worth):
        piece = candidate if plane is None else pieces.off_middle(candidate, plane, quad)
        if piece is None:
            continue
        free = taken.free(piece.points, choice.room * quad)
        if free.all() or not piece.closed:
            for part in _free_parts(piece, free, pieces.SHORTEST):
                kept.append(part)
                taken.add(part.points)
    return [piece for piece in kept if (len(piece.points) - 1) * STEP >= choice.shortest]


def _of_one_side(
    found: list[Track], alike: list[numpy.ndarray], strength: Strength, kept: list[Piece]
) -> list[Piece]:
    # Where the two sides differ each one keeps its own strong lines, beside nothing that is there.
    own = []
    for track, same in zip(found, alike, strict=True):
        if (~same).sum() * STEP > pieces.SHORTEST:
            strong = _strong_along(track, strength)
            own += pieces.strong_pieces(track, strong, (strong > _RICH.least) & ~same)
    added: list[Piece] = []
    taken = Taken([piece.points for piece in kept])
    for piece in sorted(own, key=lambda piece: -piece.worth):
        free = taken.free(piece.points, _OWN_ROOM * _RICH.room * strength.quad)
        for part in _free_parts(piece, free, _OWN_LENGTH * _RICH.shortest):
            added.append(part)
            taken.add(part.points)
    return added


def _free_parts(piece: Piece, free: numpy.ndarray, shortest: float) -> list[Piece]:
    closed = piece.closed and bool(free.all())
    return [
        Piece(piece.worth, piece.points[start:end], closed)
        for start, end in stretches(free)
        if (end - start) * STEP >= shortest
    ]
