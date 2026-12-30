# Walks over a surface that follow the direction of the quads: one triangle per step, all at once.
import numpy

from . import native
from .polylines import Line
from .surface_topology import Surface, cross, unit

_LONGEST = 250.0
_STEPS_PER_QUAD = 4
# How far from its start a walk may pass and still be bent into a ring.
_MISS_SHARE, _MAX_MISS = 0.06, 2.5
_MISS_PENALTY = 8.0
_SAME_WAY, _SOONEST = 0.9, 6.0


class Walkers:
    def __init__(
        self,
        surface: Surface,
        directions: numpy.ndarray,
        starts: numpy.ndarray,
        quad: float,
        headings: numpy.ndarray,
    ) -> None:
        edges = surface.edges
        self._surface = surface
        self._directions = directions
        self._quad = quad
        # Three rows per triangle, one for each corner and the side that leaves it.
        self._corners = surface.points[surface.triangles.ravel()]
        self._sides = surface.points[numpy.roll(surface.triangles, -1, axis=1).ravel()]
        self._sides -= self._corners
        self._outward = cross(self._sides, numpy.repeat(surface.normals, 3, axis=0))
        self._beyond = numpy.full((len(surface.triangles), 3), -1)
        self._beyond[edges.left, edges.left_corner] = edges.right
        self._beyond[edges.right, edges.right_corner] = edges.left
        self._faces = starts.copy()
        self._origin = surface.points[surface.triangles[starts]].mean(axis=1)
        self._place = self._origin.copy()
        self._first_heading = headings
        self._heading = self._first_heading.copy()
        self._entered = numpy.full(len(starts), -1)
        self._length = numpy.zeros(len(starts))
        self._trail = [self._place.copy()]

    def closing(self) -> list[tuple[float, Line]]:
        if native.LIBRARY:
            return [
                (cost, Line(numpy.concatenate((path, path[:1])), True))
                for cost, _, _, path in self._closed_natively()
            ]
        going = numpy.arange(len(self._faces))
        closed = []
        for step in range(int(_LONGEST * _STEPS_PER_QUAD)):
            going, side, landed = self._leave(going)
            if not len(going):
                break
            arrived, miss = self._arrivals(going, landed)
            closed += [
                (float(self._length[walk] + _MISS_PENALTY * lost), int(walk), step)
                for walk, lost in zip(going[arrived], miss[arrived], strict=True)
            ]
            self._enter(going, side, landed)
            going = going[~arrived & (self._length[going] < _LONGEST * self._quad)]
        path = numpy.array(self._trail)
        return [
            (cost, Line(numpy.concatenate((path[: step + 1, walk], path[:1, walk])), True))
            for cost, walk, step in closed
        ]

    def _closed_natively(self) -> list[tuple[float, int, int, numpy.ndarray]]:
        return native.ring_walks(
            int(_LONGEST * _STEPS_PER_QUAD),
            corners=self._corners,
            sides=self._sides,
            outward=self._outward,
            normals=self._surface.normals,
            directions=self._directions,
            beyond=self._beyond,
            faces=self._faces,
            origin=self._origin,
            headings=self._first_heading,
            rule=(
                self._quad,
                _LONGEST,
                _MISS_SHARE,
                _MAX_MISS,
                _MISS_PENALTY,
                _SAME_WAY,
                _SOONEST,
            ),
        )

    def _leave(self, going: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
        # The side each walk leaves its triangle through, and the point on it.
        here = self._faces[going]
        place, heading = _rows(self._place, going), _rows(self._heading, going)
        nearest = numpy.full(len(going), numpy.inf)
        side = numpy.full(len(going), -1)
        for corner in range(3):
            outward = _rows(self._outward, 3 * here + corner)
            speed = _dot(outward, heading)
            gap = _dot(_rows(self._corners, 3 * here + corner) - place, outward)
            distance = gap / numpy.where(speed > 1e-30, speed, 1.0)
            nearer = (speed > 1e-30) & (self._entered[going] != corner) & (distance < nearest)
            nearest = numpy.where(nearer, numpy.maximum(distance, 0), nearest)
            side = numpy.where(nearer, corner, side)
        leaving = (side >= 0) & (self._beyond[here, side] >= 0)
        going, side, here = going[leaving], side[leaving], here[leaving]
        landed = place[leaving] + nearest[leaving, None] * heading[leaving]
        start, edge = _rows(self._corners, 3 * here + side), _rows(self._sides, 3 * here + side)
        # Never on a corner, where the next triangle would not be the one across the side.
        along = _dot(landed - start, edge) / (_dot(edge, edge) + 1e-30)
        return going, side, start + numpy.clip(along, 0.02, 0.98)[:, None] * edge

    def _arrivals(
        self, going: numpy.ndarray, landed: numpy.ndarray
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        # The walks that pass by their own start, going the same way, and by how much they miss it.
        place = _rows(self._place, going)
        moved = landed - place
        distance = numpy.linalg.norm(moved, axis=1) + 1e-30
        back = _rows(self._origin, going) - place
        share = _dot(back, moved) / distance**2
        miss = numpy.linalg.norm(back - numpy.clip(share, 0, 1)[:, None] * moved, axis=1)
        alike = _dot(moved, _rows(self._first_heading, going)) / distance
        walked = self._length[going]
        near = miss < numpy.minimum(_MISS_SHARE * walked, _MAX_MISS * self._quad)
        passed = (share >= 0) & (share <= 1) & (alike > _SAME_WAY)
        return near & passed & (walked > _SOONEST * self._quad), miss

    def _enter(self, going: numpy.ndarray, side: numpy.ndarray, landed: numpy.ndarray) -> None:
        previous = self._faces[going]
        following = self._beyond[previous, side]
        self._length[going] += numpy.linalg.norm(landed - _rows(self._place, going), axis=1)
        self._place[going], self._faces[going] = landed, following
        self._entered[going] = numpy.argmax(
            _rows(self._beyond, following) == previous[:, None], axis=1
        )
        self._heading[going] = _turned(
            _rows(self._heading, going),
            _rows(self._surface.normals, following),
            _rows(self._directions, following),
        )
        self._trail.append(self._place.copy())


def _rows(values: numpy.ndarray, chosen: numpy.ndarray) -> numpy.ndarray:
    # Three times faster than values[chosen].
    return values.take(chosen, axis=0)


def _dot(first: numpy.ndarray, second: numpy.ndarray) -> numpy.ndarray:
    # Adding up along so short an axis is several times slower.
    product = first * second
    return product[:, 0] + product[:, 1] + product[:, 2]


def _turned(
    heading: numpy.ndarray, normals: numpy.ndarray, directions: numpy.ndarray
) -> numpy.ndarray:
    # Of the four ways the new triangle offers, the one that keeps going straight.
    flat = heading - normals * _dot(heading, normals)[:, None]
    square = cross(normals, directions)
    ahead, aside = _dot(flat, directions), _dot(flat, square)
    straight = numpy.abs(ahead) > numpy.abs(aside)
    return unit(
        numpy.where(
            straight[:, None],
            numpy.sign(ahead)[:, None] * directions,
            numpy.sign(aside)[:, None] * square,
        )
    )
