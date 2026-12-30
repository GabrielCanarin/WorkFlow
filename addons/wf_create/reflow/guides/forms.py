# The places of a shape that a person lays rings round, told from its bends alone, and one closed
# line for each. Sizes are in quads: a form with no room for a ring in that many quads is left out.
from collections.abc import Sequence

import numpy

from ...services.polylines import Spots, point_tree
from ...services.surface_topology import Walls
from ..vectors import unit
from .bumps import BUMP_SIZES, Bump, BumpSearch
from .busy_places import BEND_SIZES, BusyPlaces, bends_of
from .evened import EvenedShapes
from .form import Form, Kind

# In degrees: a swell so low that its edge hardly turns wants plain rows across it.
_EDGE = 20
_ROUNDS = 3
# In degrees: where the surface bends back by the first the rows hold to the line hardly, up to so
# many more the firmer the more it bends; where it bends only softly the line may lie anywhere near.
_LOOSE, _FIRMER, _LEAST_HOLD = 8, 22, 0.03
# What a bump is worth beside a busy place.
_BUMP_WORTH = 10
# In quads: how near the lines of two forms may come to each other.
_BETWEEN = 0.6
# The share of a bump, from its middle, that has to be calm, and the bend in degrees that is.
_INNER, _CALM = 0.6, 6


def forms(
    points: numpy.ndarray, triangles: numpy.ndarray, quad: float, mirror: float | None
) -> list[Form]:
    # mirror: where the plane between two alike sides stands. Then only one side is looked at.
    shapes = EvenedShapes(points, triangles, quad, sorted({*BUMP_SIZES, *BEND_SIZES}))
    bends, places = bends_of(shapes, mirror), point_tree(points)
    kept: list[Form] = []
    for form in _by_worth(BusyPlaces(shapes, bends, mirror).forms()):
        if _free(form, kept, quad):
            kept.append(form)
    # A soft form whose ring runs through a busy one is only what lies between them.
    search = BumpSearch(shapes, mirror)
    found = [_soft_form(bump, search.walls) for bump in search.bumps() if bump.turn >= _EDGE]
    for form in _by_worth(found):
        if _free(form, kept, quad) and _is_calm(form, bends, places, quad):
            kept.append(form)
    return kept


def _by_worth(found: Sequence[Form]) -> list[Form]:
    return sorted(found, key=lambda form: -form.worth)


def _radius(form: Form, quad: float) -> float:
    return form.around * quad / 2 / numpy.pi


def _free(form: Form, kept: Sequence[Form], quad: float) -> bool:
    return not any(
        numpy.linalg.norm(form.middle - other.middle)
        < _radius(form, quad) + 0.5 * _radius(other, quad)
        or numpy.linalg.norm(form.ring[:, None] - other.ring[None], axis=2).min() < _BETWEEN * quad
        for other in kept
    )


def _is_calm(form: Form, bends: numpy.ndarray, places: Spots, quad: float) -> bool:
    near = places.find_range(form.middle.tolist(), _INNER * _radius(form, quad))
    return not near or numpy.median(bends[[index for _, index, _ in near]]) <= _CALM


def _soft_form(bump: Bump, walls: Walls) -> Form:
    steps, turns = bump.steps.astype(float), bump.turns
    for _ in range(_ROUNDS):
        steps, turns = _eased(steps), _eased(turns)
    before = numpy.floor(steps).astype(int)
    share, every = (steps - before)[:, None], numpy.arange(len(steps))
    places = bump.rays.places
    ring = places[every, before] * (1 - share) + places[every, before + 1] * share
    facing = unit(walls.nearest(ring)[1].mean(axis=0))
    hold = numpy.clip((turns - _LOOSE) / _FIRMER, _LEAST_HOLD, 1)
    worth = bump.worth / _BUMP_WORTH
    return Form(Kind.SOFT, bump.middle, facing, ring, hold, bump.around, worth, bump.in_middle)


def _eased(ring: numpy.ndarray) -> numpy.ndarray:
    return 0.5 * ring + 0.25 * numpy.roll(ring, 1) + 0.25 * numpy.roll(ring, -1)
