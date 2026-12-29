# The ways to fill a patch with quads, given how many edges each of its sides has, that leave the
# fewest irregular vertices inside: none in a rectangle, one in a triangle or a pentagon, and
# otherwise a cut into two of those.
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache

Quad = tuple[int, int, int, int]
_Side = tuple[int, ...]
# From the middle of a triangle or a pentagon, the edges to each side.
_Spokes = tuple[int, ...]


@dataclass(frozen=True)
class Cut:
    # From a vertex of one side to a vertex of another, with this many edges.
    sides: tuple[int, int]
    places: tuple[int, int]
    length: int
    # The spokes of the part that starts on the first side, and of the other one.
    parts: tuple[_Spokes, _Spokes]


@dataclass(frozen=True)
class Filling:
    # Without spokes nor a cut it is a plain grid.
    irregular: int
    spokes: _Spokes = ()
    cut: Cut | None = None


@lru_cache(maxsize=4096)
def fillings(lengths: tuple[int, ...]) -> tuple[Filling, ...]:
    # Only the ways with the fewest irregular vertices, or none when it takes more than two.
    if any(length < 1 for length in lengths):
        raise ValueError(f"Every side needs an edge, got {lengths}.")
    if len(lengths) == 4 and lengths[:2] == lengths[2:]:
        return (Filling(0),)
    if len(lengths) in {3, 5}:
        spokes = _spokes(lengths)
        return (Filling(1, spokes),) if spokes else ()
    return tuple(Filling(2, cut=cut) for cut in _cuts(lengths))


def filled(lengths: Sequence[int], filling: Filling) -> tuple[list[Quad], int]:
    # The quads and how many vertices they add. The vertices along the sides come first, in order
    # from the first corner of the first side.
    around, starts = sum(lengths), [sum(lengths[:side]) for side in range(len(lengths))]
    sides = [
        (*range(start, start + length), (start + length) % around)
        for start, length in zip(starts, lengths, strict=True)
    ]
    weaver = _Weaver(around)
    if filling.cut:
        weaver.cut(sides, filling.cut)
    elif filling.spokes:
        weaver.star(sides, filling.spokes)
    else:
        weaver.grid(sides)
    return weaver.quads, weaver.following - around


def _spokes(lengths: Sequence[int], cut: int | None = None) -> _Spokes:
    # Each side is as long as the spokes to the sides beside it together. The middle may lie on the
    # `cut` side, which is not a border.
    if len(lengths) == 3:
        one, two, three = lengths
        twice = two + three - one, one + three - two, one + two - three
    else:
        one, two, three, four, five = lengths
        twice = (
            one + two + five - three - four,
            one + two + three - four - five,
            two + three + four - one - five,
            three + four + five - one - two,
            one + four + five - two - three,
        )
    # They are all even or all odd.
    if twice[0] % 2 or min(twice) < 0:
        return ()
    for side, each in enumerate(twice):
        if each == 0 and side != cut:
            return ()
    return tuple(each // 2 for each in twice)


def _cuts(lengths: tuple[int, ...]) -> Iterator[Cut]:
    count, longest = len(lengths), max(lengths) + 2
    for first in range(count):
        for second in range(first + 1, count):
            corners = second - first + 2
            if corners not in {3, 5} or count + 4 - corners not in {3, 5}:
                continue
            for leaving in range(1, lengths[first]):
                for arriving in range(1, lengths[second]):
                    part = (lengths[first] - leaving, *lengths[first + 1 : second], arriving)
                    # A patch closes only with an even number of edges around it.
                    shortest, most = 1 + (sum(part) + 1) % 2, longest
                    if len(part) == 2:
                        # No side of a triangle is longer than the other two.
                        shortest = max(shortest, abs(part[0] - part[1]))
                        most = min(longest, sum(part) + 1)
                    for length in range(shortest, most, 2):
                        rest = (
                            *lengths[:first],
                            leaving,
                            length,
                            lengths[second] - arriving,
                            *lengths[second + 1 :],
                        )
                        one = _spokes((*part, length), len(part))
                        other = _spokes(rest, first + 1)
                        if one and other and not (0 in one and 0 in other):
                            places = leaving, arriving
                            yield Cut((first, second), places, length, (one, other))


class _Weaver:
    def __init__(self, following: int) -> None:
        self.following = following
        self.quads: list[Quad] = []

    def _new(self, count: int) -> _Side:
        self.following += count
        return tuple(range(self.following - count, self.following))

    def grid(self, sides: Sequence[_Side]) -> None:
        # Four sides one after the other around it, the ones across from each other alike.
        below, right, top, left = sides
        if len(below) == 1:
            return
        height = len(right) - 1
        for row in range(1, height + 1):
            above = top[::-1]
            if row < height:
                above = (left[height - row], *self._new(len(below) - 2), right[row])
            self.quads += zip(below[:-1], below[1:], above[1:], above[:-1], strict=True)
            below = above

    def star(self, sides: Sequence[_Side], spokes: _Spokes) -> None:
        count = len(sides)
        feet = [side[spokes[index - 1]] for index, side in enumerate(sides)]
        along: dict[int, _Side] = {}
        if 0 in spokes:
            # The middle lies on this side, and two of the rays run along it.
            flat = spokes.index(0)
            before = spokes[flat - 1]
            centre = sides[flat][before]
            along[flat] = (centre,)
            along[(flat - 1) % count] = sides[flat][before::-1]
            along[(flat + 1) % count] = sides[flat][before:]
        else:
            (centre,) = self._new(1)
        rays = [
            along.get(index) or (centre, *self._new(spoke - 1), feet[index])
            for index, spoke in enumerate(spokes)
        ]
        for index, side in enumerate(sides):
            beside = (index + 1) % count
            corner = side[spokes[index - 1] :], sides[beside][: spokes[index] + 1]
            self.grid((*corner, rays[beside][::-1], rays[index]))

    def cut(self, sides: Sequence[_Side], cut: Cut) -> None:
        (first, second), (leaving, arriving) = cut.sides, cut.places
        inside = self._new(cut.length - 1)
        back = (sides[second][arriving], *inside, sides[first][leaving])
        part = [sides[first][leaving:], *sides[first + 1 : second], sides[second][: arriving + 1]]
        rest = [*sides[:first], sides[first][: leaving + 1], back[::-1]]
        rest += [sides[second][arriving:], *sides[second + 1 :]]
        self.star([*part, back], cut.parts[0])
        self.star(rest, cut.parts[1])
