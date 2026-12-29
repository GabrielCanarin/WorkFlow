# A ring in the shape of an egg, that is the reflection of itself across X alone, but for a knob on
# one side.
import numpy
from surface_shapes import ring

from wf_create.services.surface_topology import Surface

_AROUND, _ACROSS, _HEIGHT = 144, 72, 0.35


def egg(points: numpy.ndarray) -> numpy.ndarray:
    # What is on a round ring goes to the same place of this one.
    longer = points.copy()
    longer[:, 1] *= 1.1 + 0.2 * numpy.sign(points[:, 1]) * numpy.abs(points[:, 1])
    return longer


_PLACE = egg(1.4 * numpy.array(((0.6, -0.8, 0.0),)))[0]


def egg_ring() -> Surface:
    whole = ring(_AROUND, _ACROSS)
    return Surface.of(egg(whole.points), whole.triangles)


def ring_with_a_knob() -> Surface:
    # The knob stands out of the wall like the end of a strap, with steep flanks.
    round_ring, whole = ring(_AROUND, _ACROSS), egg_ring()
    points = round_ring.points
    outward = points - points * (1, 1, 0) / numpy.hypot(*points[:, :2].T)[:, None]
    outward /= numpy.linalg.norm(outward, axis=1)[:, None]
    away = numpy.linalg.norm(whole.points - _PLACE, axis=1)
    out = _HEIGHT * numpy.clip((0.24 - away) / 0.06, 0, 1)
    return Surface.of(whole.points + out[:, None] * outward, whole.triangles)


def on_the_knob(points: numpy.ndarray, reach: float = 0.9) -> numpy.ndarray:
    # And around it, or around its reflection.
    here = numpy.column_stack((numpy.abs(points[:, 0]), points[:, 1:]))
    return numpy.linalg.norm(here - _PLACE, axis=1) < reach


def egg_quads(around: int = 48, across: int = 24) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Quads all over the ring without its knob.
    turn, tilt = (2 * numpy.pi * numpy.arange(count) / count for count in (around, across))
    turn, tilt = (each.ravel() for each in numpy.meshgrid(turn, tilt, indexing="ij"))
    away = 1 + 0.4 * numpy.cos(tilt)
    points = (away * numpy.cos(turn), away * numpy.sin(turn), 0.4 * numpy.sin(tilt))
    number = numpy.arange(around * across).reshape(around, across)
    ahead = numpy.roll(number, -1, axis=0)
    corners = number, ahead, numpy.roll(ahead, -1, axis=1), numpy.roll(number, -1, axis=1)
    return egg(numpy.stack(points, axis=1)), numpy.stack(corners, axis=-1).reshape(-1, 4)
