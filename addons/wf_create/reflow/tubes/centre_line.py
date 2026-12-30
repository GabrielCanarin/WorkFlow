# The line along the middle of a tube: smoothed, measured, and where its rings stand.
import numpy

from ...services.polylines import lengths_along, placed

# In rings of the line's own points, how far the bend at a place is evened out.
_BEND_WIDTH = 3.0
# No ring stands closer to the next one than this share of the usual distance.
_CLOSEST = 0.45


def smoothed(values: numpy.ndarray, width: float) -> numpy.ndarray:
    # width: in rows, of the bell each row is evened out with. Past its ends the line goes on as it
    # came.
    reach = int(3 * width) + 1
    bell = numpy.exp(-0.5 * (numpy.arange(-reach, reach + 1) / max(width, 0.3)) ** 2)
    bell /= bell.sum()
    longer = numpy.pad(values, ((reach, reach), (0, 0)), mode="reflect", reflect_type="odd")
    return numpy.stack([numpy.convolve(column, bell, "valid") for column in longer.T], axis=1)


def evenly_spaced(points: numpy.ndarray, step: float) -> numpy.ndarray:
    lengths = lengths_along(points)
    count = max(2, round(lengths[-1] / step) + 1)
    return placed(numpy.linspace(0, lengths[-1], count), lengths, points)


def ways_ahead(points: numpy.ndarray) -> numpy.ndarray:
    ways = numpy.gradient(points, axis=0)
    return ways / numpy.linalg.norm(ways, axis=1)[:, None]


def sideways(way: numpy.ndarray) -> numpy.ndarray:
    # A way across this one, of any length.
    return numpy.cross(way, numpy.eye(3)[numpy.argmin(numpy.abs(way))])


def across(way: numpy.ndarray) -> numpy.ndarray:
    side = sideways(way)
    return side / numpy.linalg.norm(side)


def carried(ways: numpy.ndarray, side: numpy.ndarray) -> numpy.ndarray:
    # A way across the line at its start, carried along it without twist.
    sides = []
    for way in ways:
        side = side - way * (side @ way)
        side = side / numpy.linalg.norm(side)
        sides.append(side)
    return numpy.array(sides)


def ring_places(points: numpy.ndarray, wide: float, tight: float) -> numpy.ndarray:
    # How far along the line each ring stands: `wide` apart where it is straight, closer in a bend,
    # where they turn by `tight` (radians) from one to the next. The points are close together.
    lengths, ways = lengths_along(points), ways_ahead(points)
    turned = numpy.linalg.norm(numpy.gradient(ways, axis=0), axis=1)
    bend = turned / numpy.maximum(numpy.gradient(lengths), 1e-12)
    bend = smoothed(bend[:, None], _BEND_WIDTH)[:, 0]
    apart = tight / numpy.maximum(bend, 1e-9)
    apart = numpy.minimum(wide, numpy.maximum(apart, _CLOSEST * wide))
    rings = numpy.cumsum((1 / apart[1:] + 1 / apart[:-1]) / 2 * numpy.diff(lengths))
    rings = numpy.concatenate(([0.0], rings))
    count = max(2, round(rings[-1]) + 1)
    return numpy.interp(numpy.linspace(0, rings[-1], count), rings, lengths)
