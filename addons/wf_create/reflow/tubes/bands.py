# The stretches of the bodies that turn round an axis where most of the circle is really there.
from collections.abc import Iterable
from dataclasses import replace

import numpy

from ...services.surface_topology import connected_labels
from ..guides.stretches import bridged, stretches
from .profiles import TURNS, Profile, share_off

# How much of the circle there must be.
_LEAST_THERE = 0.55
# Something that is missing for more degrees of the circle than this, and higher than so many quads,
# winds round the body: the rows under it are left alone.
_WINDING, _HIGH = 60, 1.5
# In quads: a gap shorter than this is passed over; an end this close to a tip that is this narrow
# goes on into it; so close to the axis it is closed; and the least radius of a band.
_GAP, _TO_TIP, _NARROW, _CLOSED, _THINNEST = 1.2, 5.0, 6.0, 3.0, 3.0
# How much of a band must not be on another one.
_LEAST_NEW = 0.7


def bands(bodies: Iterable[Profile], quad: float, shortest: float) -> list[Profile]:
    # shortest: in quads.
    found: list[Profile] = []
    for body in bodies:
        apart = body.step / quad
        for start, end in stretches(bridged(_there(body, quad), _GAP / apart)):
            if (end - start) * apart <= shortest:
                continue
            band = _led_to_tips(body, start, end, quad)
            is_new = share_off(band.points, band.ways, found, quad) > _LEAST_NEW
            if is_new and band.points[:, 0].max() > _THINNEST * quad:
                found.append(band)
    return found


def _there(body: Profile, quad: float) -> numpy.ndarray:
    # The places with enough of the circle and nothing that winds round them.
    good = body.there.mean(axis=1) >= _LEAST_THERE
    missing = ~body.there
    places, turns = numpy.nonzero(missing)
    numbers = numpy.arange(missing.size).reshape(missing.shape)
    along = missing[:-1] & missing[1:]
    round_ = missing & numpy.roll(missing, -1, axis=1)
    labels = connected_labels(
        missing.size,
        numpy.concatenate((numbers[:-1][along], numbers[round_])),
        numpy.concatenate((numbers[1:][along], numpy.roll(numbers, -1, axis=1)[round_])),
    )[missing.ravel()]
    for label in numpy.unique(labels):
        gap = labels == label
        high = (numpy.ptp(places[gap]) + 1) * body.step
        wide = len(numpy.unique(turns[gap])) * 360 / len(TURNS)
        if high > _HIGH * quad and wide > _WINDING:
            good[places[gap]] = False
    return good


def _led_to_tips(body: Profile, start: int, end: int, quad: float) -> Profile:
    count, away = len(body), body.points[:, 0]
    if start * body.step < _TO_TIP * quad and away[: start + 1].max() < _NARROW * quad:
        start = 0
    if (count - end) * body.step < _TO_TIP * quad and away[end - 1 :].max() < _NARROW * quad:
        end = count
    near = _CLOSED * quad / body.step
    capped = (
        bool(start < near and away[start] < _CLOSED * quad),
        bool(end > count - near and away[end - 1] < _CLOSED * quad),
    )
    return replace(body.part(start, end), capped=capped)
