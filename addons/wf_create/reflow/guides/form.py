# A form that a person lays rings round, and the plane it is looked at in.
from dataclasses import dataclass
from enum import Enum

import numpy

from ...services.surface_topology import Walls
from ..vectors import unit

# In quads: how far above the plane a look starts, and how deep it goes.
_ABOVE, _DEPTH = 4, 9


class Kind(Enum):
    # A small place full of bends with calm surface all round it.
    BUSY = "busy"
    # A boss or a hollow that is calm itself.
    SOFT = "soft"


@dataclass(frozen=True)
class Form:
    kind: Kind
    middle: numpy.ndarray
    facing: numpy.ndarray
    # The closed line round it, whose end does not repeat its start, and how firmly the rows hold
    # to it at each point, up to 1.
    ring: numpy.ndarray
    hold: numpy.ndarray
    # The length of the line, in quads.
    around: float
    worth: float
    # Whether it lies on the plane between two alike sides.
    in_middle: bool


def frame(facing: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Two ways across. The first is level where it can be, so that both sides and both ends of a
    # form are cut alike.
    level = numpy.array([1.0, 0, 0]) if abs(facing[0]) < 0.9 else numpy.array([0, 1.0, 0])
    first = unit(level - (level @ facing) * facing)
    return first, numpy.cross(facing, first)


def laid(
    walls: Walls, middle: numpy.ndarray, facing: numpy.ndarray, flat: numpy.ndarray, quad: float
) -> numpy.ndarray:
    # Places of the plane through the middle, on the surface as it is seen from outside.
    first, second = frame(facing)
    found, back = [], (-facing).tolist()
    for along, aside in flat:
        place = middle + along * first + aside * second
        above = (place + _ABOVE * quad * facing).tolist()
        hit = walls.ray_cast(above, back, _DEPTH * quad)
        found.append(hit[0] if hit[0] is not None else walls.find_nearest(place.tolist())[0])
    return numpy.array(found)
