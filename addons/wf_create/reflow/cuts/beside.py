# A part that gets as many vertices along a cut as the other side of it has, also where its own two
# sides are not each other's image across the mirror: each of them is then made on its own.
from collections.abc import Sequence
from dataclasses import replace

import numpy

from ...services.polylines import Line, above_mirror, point_tree, reflected
from .borders import Part, border_along, image, running_beside
from .more import with_more, with_one_more

# In quads: how far a vertex of a border that is alike on both sides is from the image of another
# one, and what lies exactly on the mirror.
_UNLIKE, _ON_MIRROR = 0.3, 1e-3


def beside(part: Part, line: Line, cuts: Sequence[Line], places: numpy.ndarray) -> Part:
    # cuts: all of this part. places: of the vertices on the other side.
    if stays_alike(part, line):
        return running_beside(part, line, places)
    made, mirror = replace(part, mirror=None), part.mirror
    ways = [(line, places)]
    if mirror is not None:
        cuts = [*cuts, *(image(cut, mirror) for cut in cuts)]
        if not part.crossed_by(line):
            ways.append((image(line, mirror), reflected(places, mirror)))
    for way, goals in ways:
        made = _one_side(made, way, cuts, goals)
    return replace(made, mirror=mirror)


def _one_side(part: Part, line: Line, cuts: Sequence[Line], places: numpy.ndarray) -> Part:
    if line.closed:
        return running_beside(part, line, places)
    if (len(border_along(part.mesh, line)) - len(places)) % 2:
        part = with_one_more(part, line, cuts) or part
    return with_more(running_beside(part, line, places), line, cuts, len(places))


def stays_alike(part: Part, line: Line) -> bool:
    # Where a cut goes over the mirror in the middle of a quad, a row that starts beside it is the
    # only way to one vertex more or fewer.
    if part.mirror is None:
        return False
    border = part.mesh.points[border_along(part.mesh, line)]
    there = part.mesh.points[border_along(part.mesh, image(line, part.mirror))]
    if len(there) != len(border):
        return False
    away = point_tree(there).nearest(reflected(border, part.mirror))[1]
    if away.max() > _UNLIKE * part.quad:
        return False
    over = numpy.abs(above_mirror(border, part.mirror)) < _ON_MIRROR * part.quad
    return line.closed or not part.crossed_by(line) or bool(over.any())


def other_side(part: Part, line: Line, border: Sequence[int]) -> list[int]:
    # The vertices along the image of a cut, in the order of those along the cut itself. Where the
    # quads are uneven the nearest one to the image of a vertex can be that of another one.
    goals = reflected(part.mesh.points[border], part.mirror)
    found = border_along(part.mesh, image(line, part.mirror))
    if len(found) != len(border):
        return point_tree(part.mesh.points).nearest(goals)[0].tolist()
    turned = [way[at:] + way[:at] for way in (found, found[::-1]) for at in range(len(way))]
    return min(
        turned,
        key=lambda way: float(numpy.linalg.norm(part.mesh.points[way] - goals, axis=1).sum()),
    )
