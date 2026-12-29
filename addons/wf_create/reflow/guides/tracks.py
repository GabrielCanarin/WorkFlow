# The lines of a shape in even steps on its surface, and what both of its sides have of them.
from dataclasses import dataclass

import numpy

from ...core.mirror import Plane
from ...services.polylines import Line, point_tree, reflected, resampled, smoothed
from ...services.surface_topology import Walls
from .strength import within
from .stretches import STEP, opened, stretches, ways_of

_ROUNDS = 10
# In quads: the shortest line looked at.
SHORTEST = 4
# In quads and as a cosine: how near and how alike a line of the other side runs that is the same.
_SAME_PLACE, _SAME_WAY = 0.8, 0.8


@dataclass(frozen=True)
class Track:
    # A closed one does not repeat its first point.
    points: numpy.ndarray
    closed: bool
    # Whether it follows a crest, or else a corner line.
    crest: bool


def laid_evenly(walls: Walls, line: Line, quad: float) -> numpy.ndarray:
    return walls.nearest(smoothed(resampled(line, STEP * quad), _ROUNDS).points)[0]


def tracks_on(walls: Walls, lines: list[Line], quad: float, *, crest: bool) -> list[Track]:
    tracks = []
    for line in lines:
        if line.length < SHORTEST * quad:
            continue
        points = laid_evenly(walls, line, quad)
        if line.closed and numpy.linalg.norm(points[0] - points[-1]) < 0.1 * STEP * quad:
            points = points[:-1]
        tracks.append(Track(points, line.closed, crest))
    return tracks


def parts_where(track: Track, chosen: numpy.ndarray) -> list[Track]:
    if chosen.all():
        return [track]
    points = track.points
    if track.closed:
        points, chosen = opened(points, chosen)
    return [
        Track(points[start:end], closed=False, crest=track.crest)
        for start, end in stretches(chosen)
        if (end - start) * STEP > SHORTEST
    ]


def seen_on_both(tracks: list[Track], plane: Plane, quad: float) -> list[numpy.ndarray]:
    # Where each track lies on what is, reflected, one of them too.
    ways = [ways_of(track.points, track.closed) for track in tracks]
    points, all_ways = (
        point_tree(numpy.concatenate([track.points for track in tracks])),
        numpy.concatenate(ways),
    )
    seen = []
    for track, way in zip(tracks, ways, strict=True):
        there = way * [-1, 1, 1]
        places = reflected(track.points.astype(float), plane)
        place, beside, _ = within(points, places, _SAME_PLACE * quad)
        same = numpy.abs((all_ways[beside] * there[place]).sum(axis=1)) > _SAME_WAY
        seen.append(numpy.bincount(place[same], minlength=len(places)) > 0)
    return seen
