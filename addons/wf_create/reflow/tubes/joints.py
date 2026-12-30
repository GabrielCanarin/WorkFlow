# What stands on a band: where its foot is, the opening it gets in the grid of the band, and how
# many columns of the band end or begin at it.
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy

from .band_ends import Stretch
from .openings import Opening
from .row_heights import Rows, half_turn, read_round, spread_round

# The angles the foot is read at, round the middle of the joint, and how wide a place of it weighs
# in, in radians.
_ANGLES = numpy.linspace(-numpy.pi, numpy.pi, 49)[:-1]
_WEIGHT = 0.3
# The top or the bottom of an opening has at least two columns, and both sides at least so many
# edges less than the joint.
_LEAST_SUM, _LEAST_WIDE = 4, 6
# In quads, the widest that a column may be where a band ends in a cap, and how many of its columns
# a joint may give for that.
_WIDEST, _MOST_GIVEN = 1.6, 0.62


@dataclass(frozen=True)
class Joint:
    # The closed row that stays, round what stands there.
    row: list[int]
    # The middle of the foot: the angle, the place of the profile and how far the band is from the
    # axis there.
    turn: float
    place: float
    radius: float
    # In quads, by angle: how far from the middle the foot reaches.
    foot: numpy.ndarray
    # The opening: its first row, how many rows high it is, and how many columns end at its top
    # more than begin at its bottom.
    first: int
    high: int
    given: int = 0

    @property
    def tall(self) -> float:
        return 2 * self.half_tall

    @property
    def half_tall(self) -> float:
        return numpy.abs(numpy.sin(_ANGLES) * self.foot).max()

    @property
    def wide(self) -> float:
        return numpy.abs(numpy.cos(_ANGLES) * self.foot).max() * 2

    @property
    def last(self) -> int:
        return self.first + self.high

    @property
    def across(self) -> int:
        # Edges at the top and the bottom together.
        return len(self.row) - 2 * self.high

    @property
    def top(self) -> int:
        return (self.across - self.given) // 2

    @property
    def bottom(self) -> int:
        return (self.across + self.given) // 2

    def outline(self, quad: float, step: float) -> tuple[numpy.ndarray, numpy.ndarray]:
        # The turn and the place of each vertex of the opening on the foot, from the start of its
        # top on, round it. step: from place to place.
        top, bottom, high = self.top, self.bottom, self.high
        down, up = numpy.linspace(-1, 1, high + 1)[1:-1], numpy.linspace(1, -1, high + 1)[1:-1]
        x = numpy.concatenate(
            (
                numpy.linspace(-1, 1, top + 1),
                numpy.ones(high - 1),
                numpy.linspace(1, -1, bottom + 1),
                -numpy.ones(high - 1),
            )
        )
        y = numpy.concatenate((-numpy.ones(top + 1), down, numpy.ones(bottom + 1), up))
        angles = numpy.unwrap(numpy.arctan2(y * self.half_tall, x * self.wide / 2))
        even = angles[0] + numpy.arange(len(x)) * 2 * numpy.pi / len(x)
        even += (angles - even).mean()
        angles = 0.5 * angles + 0.5 * even
        reach = read_round(angles, _ANGLES, self.foot)
        return (
            self.turn + numpy.cos(angles) * reach * quad / self.radius,
            self.place + numpy.sin(angles) * reach * quad / step,
        )


def joint_of(stretch: Stretch, opening: Opening, rows: Rows, margin: float) -> Joint | None:
    # margin: in quads, how far from the foot the grid ends.
    turns, places = stretch.on_profile(_foot(stretch, opening))
    on_band = ~numpy.isnan(places)
    if not on_band.any():
        return None
    turns, places, step = turns[on_band], places[on_band], stretch.region.band.step
    turn = float(numpy.arctan2(numpy.sin(turns).mean(), numpy.cos(turns).mean()))
    lowest, highest = numpy.percentile(places, [3, 97])
    middle = (lowest + highest) / 2
    radii = stretch.radii
    radius = numpy.interp(numpy.median(places), numpy.arange(len(radii)), radii)
    x = half_turn(turns - turn) * radius / stretch.quad
    y = (places - middle) * step / stretch.quad
    foot = spread_round(_ANGLES, numpy.arctan2(y, x), numpy.hypot(x, y), _WEIGHT, 1e-9) + margin
    joint = Joint(opening.row, turn, middle, radius, foot, 0, 1)
    return _in_rows(joint, rows, stretch.quad / step)


def _foot(stretch: Stretch, opening: Opening) -> list[int]:
    # Where the band ends round the joint.
    sheet, inside = stretch.region.sheet, stretch.region.inside
    beside, quads = sheet.beside[opening.beside], sheet.mesh.quads[opening.beside]
    touching = (beside >= 0) & inside[beside]
    ends = quads[touching], numpy.roll(quads, -1, axis=1)[touching]
    return numpy.unique(numpy.concatenate(ends)).tolist()


def _in_rows(joint: Joint, rows: Rows, quad: float) -> Joint | None:
    # The opening in whole rows of the grid. quad: in places of the profile.
    numbers, last = numpy.arange(len(rows.places)), len(rows.places) - 1
    edges, reach = len(joint.row), joint.half_tall * quad
    high = max(1, round(edges * joint.tall / (joint.tall + joint.wide) / 2))
    middle, below, above = (
        numpy.interp(place, rows.places, numbers)
        for place in (joint.place, joint.place - reach, joint.place + reach)
    )
    high = min(high, max(1, min((edges - _LEAST_WIDE) // 2, round(above - below))))
    first = min(max(1, round(middle - high / 2)), last - 1 - high)
    return replace(joint, first=first, high=high) if first >= 0 else None


def with_columns(stretch: Stretch, joints: Sequence[Joint]) -> list[Joint] | None:
    # The columns that differ between both ends of the band, shared out among the joints; none
    # where they cannot take them.
    if not joints:
        same = stretch.stop is None or len(stretch.stop.vertices) == len(stretch.start.vertices)
        return [] if same else None
    joints = [replace(joint, given=joint.across % 2) for joint in joints]
    wanted = _columns_wanted(stretch, joints)
    if (sum(joint.given for joint in joints) - wanted) % 2:
        if stretch.stop:
            return None
        wanted += 1
    while missing := wanted - sum(joint.given for joint in joints):
        given = 2 if missing > 0 else -2
        able = [
            number
            for number, joint in enumerate(joints)
            if abs(joint.given + given) <= joint.across - _LEAST_SUM
        ]
        if able:
            number = min(able, key=lambda at: abs(joints[at].given + given) / joints[at].across)
            joints[number] = replace(joints[number], given=joints[number].given + given)
            continue
        # A lower opening leaves more columns that end at it, but it needs a row.
        lower = [number for number, joint in enumerate(joints) if joint.high > 1]
        if max(joint.high for joint in joints) <= 2:
            return None
        number = max(lower, key=lambda at: joints[at].high / len(joints[at].row))
        joint = joints[number]
        joints[number] = replace(joint, first=joint.first + joint.high % 2, high=joint.high - 1)
    return joints


def _columns_wanted(stretch: Stretch, joints: Sequence[Joint]) -> int:
    # How many columns more there are at the end than at the start.
    count = len(stretch.start.vertices)
    if stretch.stop:
        return len(stretch.stop.vertices) - count
    needed = 2 * numpy.pi * stretch.radii.max() / (_WIDEST * stretch.quad)
    most = [min(joint.across - _LEAST_SUM, int(_MOST_GIVEN * joint.across)) for joint in joints]
    return min(int(numpy.ceil(needed)) - count, sum(most))
