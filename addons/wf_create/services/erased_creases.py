# Which creases of a mesh the user erased. The same crease comes out a little different when the
# quads change size, so it is told by where it runs. Lengths are in quads.
from collections.abc import Sequence

import numpy

from ..core.mirror import Plane
from .polylines import Line, point_tree, reflected, resampled, samples

# How close two lines are to be the same one, and along how much of it. Two corners of the mesh are
# farther apart than this.
_SAME_PLACE, _MOSTLY = 0.3, 0.5
_STEP = 0.2


def are_erased(
    creases: Sequence[Line], erased: Sequence[Line], planes: Sequence[Plane], quad: float
) -> list[bool]:
    # The creases are those of one part of the mesh, and the others may have been erased on another.
    if not erased:
        return [False] * len(creases)
    whole = list(erased)
    for plane in planes:
        whole += [Line(reflected(line.points, plane), line.closed) for line in whole]
    tree = point_tree(samples(whole, _STEP * quad)[0])
    return [
        numpy.mean([tree.find(place)[2] < _SAME_PLACE * quad for place in even.points.tolist()])
        >= _MOSTLY
        for even in (resampled(crease, _STEP * quad) for crease in creases)
    ]


def toggled(
    crease: Line, erased: Sequence[Line], planes: Sequence[Plane], quad: float
) -> list[Line]:
    # The erased ones after a click on the crease: with it, or without all that runs along it.
    if not are_erased([crease], erased, planes, quad)[0]:
        return [*erased, crease]
    return [
        line
        for line in erased
        if not are_erased([line], [crease], planes, quad)[0]
        and not are_erased([crease], [line], planes, quad)[0]
    ]
