# The rows of edges the engine has to hold so that the quads around a guide stay in order. A guide
# only says which way they run: from its middle the row goes where the flow takes it. A corner of
# the model is the exception, held where it is.
import numpy

from .polylines import Line, resampled, samples, smoothed, tangents
from .surface_drawn import apart
from .surface_rings import Kept
from .surface_topology import Surface, cross
from .surface_walks import Walkers

# In quads: the shortest row worth holding and how far it stays from the others.
_SHORTEST, _APART = 4.0, 2.5
_CORNERS_APART = 1.0
# A row around a closed guide that ends this close to its start is a ring too.
_CLOSES = 2.0
_STEP, _BLUR = 0.5, 8


def held_rows(
    surface: Surface,
    directions: numpy.ndarray,
    guides: list[Line],
    is_corner: list[bool],
    quad: float,
) -> list[Line]:
    held: list[Line] = []
    for guide in (guide for guide, corner in zip(guides, is_corner, strict=True) if corner):
        even = resampled(guide, _STEP * quad)
        taken = samples(held, _STEP * quad)
        parts = apart(even, taken, _CORNERS_APART * quad)
        held += [part for part in parts if part.length >= _CORNERS_APART * quad]
    kept = Kept()
    for corner in held:
        kept.add(corner, is_ring=False)
    flowing = [guide for guide, corner in zip(guides, is_corner, strict=True) if not corner]
    for stream in _streams(surface, directions, flowing, quad):
        if kept.leaves_room_for(stream, _APART * quad, quad):
            kept.add(stream, is_ring=False)
            held.append(stream)
    return held


def _streams(
    surface: Surface, directions: numpy.ndarray, guides: list[Line], quad: float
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
        closes = guide.closed and numpy.linalg.norm(points[-1] - points[0]) < _CLOSES * quad
        if closes:
            points = numpy.concatenate((points, points[:1]))
        found.append(Line(points, closes))
    return [
        smoothed(resampled(line, _STEP * quad), _BLUR)
        for line in found
        if line.length >= _SHORTEST * quad
    ]
