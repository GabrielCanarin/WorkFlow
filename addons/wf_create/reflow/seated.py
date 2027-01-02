# The task of a path as it is worked: sound, in its seat, with both sides of its mirrors alike, and
# with what the user drew and painted moved along.
from dataclasses import replace

import numpy

from ..runtime.path_run import PathTask
from ..services.surface_mirror import with_other_sides
from .by_hand import ByHand
from .seat import Seat
from .sound import sound


def seated(task: PathTask) -> tuple[PathTask, Seat]:
    points, triangles = sound(task.points.astype(numpy.float64), task.triangles)
    # A part of a larger mesh has its seat already, and both sides.
    seat = Seat() if task.middle is not None else Seat.of(points, task.planes)
    points, planes = seat.placed(points), tuple(map(seat.plane, task.planes))
    if planes:
        points, triangles = with_other_sides(points, triangles, planes)
    if task.middle is None:
        by_hand = ByHand.of(task).seated(seat, planes)
        task = replace(task, strokes=by_hand.strokes, drawing=by_hand.drawing)
    return replace(task, points=points, triangles=triangles, planes=planes), seat
