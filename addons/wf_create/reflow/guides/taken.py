# Where lines lie already, so that no other runs beside them.
import numpy

from ...services.polylines import Spots, point_tree


class Taken:
    # The points grow in number. Small trees are joined as they come, so that not all of them are
    # laid out again for every new line.
    def __init__(self, lines: list[numpy.ndarray] | None = None) -> None:
        self._trees: list[tuple[numpy.ndarray, Spots]] = []
        for line in lines or []:
            self.add(line)

    def add(self, points: numpy.ndarray) -> None:
        while self._trees and len(self._trees[-1][0]) <= len(points):
            points = numpy.concatenate((self._trees.pop()[0], points))
        self._trees.append((points, point_tree(points)))

    def free(self, points: numpy.ndarray, room: float) -> numpy.ndarray:
        # Which of the points have nothing within this room.
        free = numpy.ones(len(points), dtype=bool)
        for _, tree in self._trees:
            free &= tree.nearest(points)[1] > room
        return free
