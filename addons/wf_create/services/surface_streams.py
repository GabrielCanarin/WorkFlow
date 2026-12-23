# The rows of edges the engine has to hold so that the quads around a drawn line stay in order. The
# line only says which way they run: from its middle the row goes where the flow takes it.
from collections.abc import Sequence

import numpy

from .polylines import Line, resampled, smoothed, tangents
from .surface_rings import Kept
from .surface_topology import Surface, cross
from .surface_walks import Walkers

# In quads: the shortest row worth holding and how far it stays from the others.
_SHORTEST, _APART = 4.0, 2.5
# A row around a closed guide that ends this close to its start is a ring too.
_CLOSES = 2.0
_STEP, _BLUR = 0.5, 8


def held_rows(
    surface: Surface,
    directions: numpy.ndarray,
    guides: Sequence[Line],
    lines: Sequence[Line],
    quad: float,
) -> list[Line]:
    # Only the new ones, with room between them and the lines.
    kept, held = Kept(), []
    for line in lines:
        kept.add(resampled(line, _STEP * quad), is_ring=False)
    for stream in _streams(surface, directions, guides, quad):
        if kept.leaves_room_for(stream, _APART * quad, quad):
            kept.add(stream, is_ring=False)
            held.append(stream)
    return held


def _streams(
    surface: Surface, directions: numpy.ndarray, guides: Sequence[Line], quad: float
) -> list[Line]:
    # From the middle of each guide both ways, until it is as long.
    guides = [guide for guide in guides if guide.length > _SHORTEST * quad]
    if not guides:
        return []
    tree = surface.tree()
    starts, ways = [], []
    for guide in guides:
        even = resampled(guide, _STEP * quad)
        middle = len(even.points) // 2
        starts.append(tree.find_nearest(even.points[middle].tolist())[2])
        ways.append(tangents(even)[middle])
    starts = numpy.array(starts)
    ahead = directions[starts]
    aside = cross(surface.normals[starts], ahead)
    on, over = ((way * ways).sum(axis=1)[:, None] for way in (ahead, aside))
    headings = numpy.where(
        numpy.abs(on) > numpy.abs(over), numpy.sign(on) * ahead, numpy.sign(over) * aside
    )
    reach = numpy.array([guide.length / 2 for guide in guides])
    back, forth = (
        Walkers(surface, directions, starts, quad, sign * headings).as_far_as(reach)
        for sign in (-1, 1)
    )
    found = []
    for guide, before, after in zip(guides, back, forth, strict=True):
        points = numpy.concatenate((before[:0:-1], after))
        ring = _closed(points, _CLOSES * quad) if guide.closed else None
        found.append(Line(points, False) if ring is None else Line(ring, True))
    return [
        smoothed(resampled(line, _STEP * quad), _BLUR)
        for line in found
        if line.length >= _SHORTEST * quad
    ]


def _closed(points: numpy.ndarray, reach: float) -> numpy.ndarray | None:
    # Up to where the row comes back to its start: it may go around in less than the guide does.
    half = len(points) // 2
    away = numpy.linalg.norm(points[half:] - points[0], axis=1)
    if away.min() > reach:
        return None
    return numpy.concatenate((points[: half + int(away.argmin()) + 1], points[:1]))
