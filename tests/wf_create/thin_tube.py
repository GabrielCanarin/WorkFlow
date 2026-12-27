# An open tube with a thin wall, whose outside and inside meet at a rim on each end.
import numpy

from wf_create.services.polylines import Line

RADIUS, HEIGHT, WALL = 1.0, 2.0, 0.03


def thin_tube(around: int, along: int):
    # Its quads face out of the wall. The rings go from the lower rim up the outside to the upper
    # one, which is number `along`, and down the inside.
    turn = numpy.linspace(0, 2 * numpy.pi, around, endpoint=False)
    levels = numpy.linspace(0, HEIGHT, along + 1)
    out = numpy.full(2 * along, RADIUS)
    out[along:] -= WALL
    out[[0, along]] = RADIUS - WALL / 2
    height = numpy.concatenate((levels, levels[-2:0:-1]))
    points = numpy.stack(
        (
            (out[:, None] * numpy.cos(turn)).ravel(),
            (out[:, None] * numpy.sin(turn)).ravel(),
            numpy.repeat(height, around),
        ),
        axis=1,
    )
    first = numpy.arange(len(points)).reshape(-1, around)
    ahead = numpy.roll(first, -1, axis=1)
    above, above_ahead = numpy.roll(first, -1, axis=0), numpy.roll(ahead, -1, axis=0)
    return points, numpy.stack((first, ahead, above_ahead, above), axis=2).reshape(-1, 4)


def rim_at(height: float, count: int = 200) -> Line:
    # Around the middle of the wall.
    turn, out = numpy.linspace(0, 2 * numpy.pi, count + 1), RADIUS - WALL / 2
    x, y = out * numpy.cos(turn), out * numpy.sin(turn)
    return Line(numpy.stack((x, y, numpy.full_like(x, height)), axis=1), closed=True)
