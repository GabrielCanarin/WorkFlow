# Where a shape is worked. A tiny shape, a huge one and one far from the middle of the scene run out
# of digits, and what leads the rows wants the mirror across the first axis and at its zero.
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Self

import numpy

from ..core.mirror import Plane

# In sizes of the shape: one that lies farther out is moved to the middle.
_FAR = 4


@dataclass(frozen=True)
class Seat:
    # Which axis of the shape becomes the first one.
    first: int = 0
    move: numpy.ndarray = field(default_factory=lambda: numpy.zeros(3))
    scale: float = 1.0

    @classmethod
    def of(cls, points: numpy.ndarray, planes: Sequence[Plane]) -> Self:
        first = min((plane.axis for plane in planes), default=0)
        low, high = points.min(axis=0), points.max(axis=0)
        middle, size = (low + high) / 2, float((high - low).max())
        move = middle if numpy.abs(middle).max() > _FAR * size else numpy.zeros(3)
        for plane in planes:
            move[plane.axis] = plane.place
        # A power of two costs no digit.
        return cls(first, move, 2.0 ** -round(numpy.log2(size)))

    def placed(self, points: numpy.ndarray) -> numpy.ndarray:
        return self.turned((points - self.move) * self.scale)

    def turned(self, ways: numpy.ndarray) -> numpy.ndarray:
        return ways[:, (numpy.arange(3) + self.first) % 3]

    def plane(self, plane: Plane) -> Plane:
        place = float((plane.place - self.move[plane.axis]) * self.scale)
        return replace(plane, axis=(plane.axis - self.first) % 3, place=place)

    def back(self, points: numpy.ndarray) -> numpy.ndarray:
        return points[:, (numpy.arange(3) - self.first) % 3] / self.scale + self.move
