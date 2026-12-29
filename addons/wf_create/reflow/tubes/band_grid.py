# Where the vertices of a band lie that is laid again, as angles and places of the profile: evened
# between its ends and the feet of its joints, and leaning with the lines of the shape.
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy

from ...services.surface_topology import grown
from ..native import LIBRARY, address, as_doubles, as_indices
from ..quad_mesh import edges_of
from .band_ends import Stretch
from .joints import Joint
from .row_heights import Rows
from .weave import IN_BLOCK, Woven

# How hard a vertex is held at the height of its row, on a line of the shape and elsewhere.
_ON_LINE, _HELD = 4.0, 0.6
# How much more a vertex goes by those beside it in its row than by those above and below; more
# still between the last joint and a cap.
_LEVEL, _LEVEL_IN_CAP = 1.5, 3.0
_ROUNDS = 1500
# So many edges round a joint are evened over the surface later on.
_ROUND_JOINT = 5


@dataclass(frozen=True)
class BandGrid:
    # The new quads with only the vertices they have, in the order of their numbers.
    vertices: numpy.ndarray
    quads: numpy.ndarray
    pairs: numpy.ndarray
    turns: numpy.ndarray
    places: numpy.ndarray
    # Which vertices the mesh has already, which lie in the block of a cap, and which are close
    # to a joint.
    is_old: numpy.ndarray
    in_block: numpy.ndarray
    round_joint: numpy.ndarray

    def numbers_of(self, vertices: Sequence[int]) -> numpy.ndarray:
        return numpy.searchsorted(self.vertices, vertices)


def grid_of(stretch: Stretch, woven: Woven, rows: Rows, joints: Sequence[Joint]) -> BandGrid:
    vertices, quads = numpy.unique(woven.quads, return_inverse=True)
    quads = quads.reshape(-1, 4)
    is_new = vertices >= woven.free
    turns, places = numpy.zeros((2, len(vertices)))
    row = numpy.full(len(vertices), IN_BLOCK)
    for values, given in ((turns, woven.turns), (places, woven.places), (row, woven.rows)):
        values[is_new] = given[vertices[is_new] - woven.free]
    in_block = is_new & (row == IN_BLOCK)
    at_joint = numpy.zeros(len(vertices), dtype=bool)
    for joint, outline in zip(joints, woven.outlines, strict=True):
        at = numpy.searchsorted(vertices, outline)
        turns[at], places[at] = joint.outline(stretch.quad, stretch.region.band.step)
        at_joint[at] = True
    is_free = is_new & ~in_block & ~at_joint
    for end in filter(None, (stretch.start, woven.stop)):
        at = numpy.searchsorted(vertices, end.vertices)
        turns[at], places[at] = end.turns, end.places
    pairs = edges_of(quads)
    outside = pairs[~in_block[pairs].any(axis=1)]
    beside = grown(at_joint, outside, _ROUND_JOINT)
    grid = BandGrid(
        vertices, quads, pairs, turns, places, ~is_new, in_block, at_joint | beside & is_free
    )
    weights = _weights(row, outside, joints, stretch.stop is None)
    hold = numpy.where(numpy.isin(row, list(rows.lines)), _ON_LINE, _HELD)
    turns, places = _settled(grid, outside, weights, hold, is_free)
    leaning = _leaning(rows, turns, places)
    return replace(grid, turns=turns, places=numpy.where(is_free, places + leaning, places))


def _weights(
    row: numpy.ndarray, pairs: numpy.ndarray, joints: Sequence[Joint], capped: bool
) -> numpy.ndarray:
    first, second = row[pairs].T
    beyond = max((joint.last for joint in joints), default=0) + 1
    more = numpy.where(first >= beyond, _LEVEL_IN_CAP if capped else _LEVEL, _LEVEL)
    return 1 + numpy.where(first == second, more, 0.0)


def _settled(
    grid: BandGrid,
    pairs: numpy.ndarray,
    weights: numpy.ndarray,
    hold: numpy.ndarray,
    is_free: numpy.ndarray,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    turns, places = as_doubles(grid.turns.copy()), as_doubles(grid.places.copy())
    LIBRARY.tubes_settled(
        len(turns),
        len(pairs),
        address(as_indices(pairs)),
        address(as_doubles(weights)),
        address(as_doubles(hold)),
        address(is_free.astype(numpy.int8)),
        _ROUNDS,
        address(turns),
        address(places),
    )
    return turns, places


def _leaning(rows: Rows, turns: numpy.ndarray, places: numpy.ndarray) -> numpy.ndarray:
    # How far each vertex goes along the profile with the lines above and below it.
    numbers = sorted(rows.lines)
    off = [rows.lines[number].at(turns) - rows.places[number] for number in numbers]
    level = numpy.zeros(len(turns))
    off = numpy.array([level, *off, level])
    stops = numpy.array(
        [
            rows.places[0] - 1e-6,
            *(rows.places[number] for number in numbers),
            rows.places[-1] + 1e-6,
        ]
    )
    above = numpy.clip(numpy.searchsorted(stops, places) - 1, 0, len(stops) - 2)
    share = numpy.clip((places - stops[above]) / (stops[above + 1] - stops[above]), 0, 1)
    at = numpy.arange(len(turns))
    return (1 - share) * off[above, at] + share * off[above + 1, at]


def spanned(
    points: numpy.ndarray, pairs: numpy.ndarray, is_free: numpy.ndarray, rounds: int = _ROUNDS
) -> numpy.ndarray:
    # The free points each in the middle of those they share an edge with.
    points = as_doubles(points.copy())
    LIBRARY.tubes_spanned(
        len(points),
        len(pairs),
        address(as_indices(pairs)),
        address(is_free.astype(numpy.int8)),
        rounds,
        address(points),
    )
    return points
