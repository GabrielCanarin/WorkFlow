# The cheapest way to part two places that links hold together: the largest flow between them fills
# just the links to cut.
import math
from collections.abc import Sequence
from typing import NamedTuple


class Link(NamedTuple):
    one: int
    other: int
    # Without end for a link that may not be cut.
    price: float


def cheapest_cut(links: Sequence[Link], start: int, goal: int) -> set[int] | None:
    # The numbers of the links to cut. None where no cut parts the two.
    around: dict[int, list[int]] = {start: [], goal: []}
    # Each link there and back, one after the other.
    room: list[float] = []
    for number, link in enumerate(links):
        around.setdefault(link.one, []).append(2 * number)
        around.setdefault(link.other, []).append(2 * number + 1)
        room += [link.price, link.price]
    ends = [end for link in links for end in (link.other, link.one)]
    while True:
        reached = _reached(around, ends, room, start)
        if goal not in reached:
            return {
                number
                for number, link in enumerate(links)
                if (link.one in reached) != (link.other in reached)
            }
        way, place = [], goal
        while place != start:
            way.append(reached[place])
            place = ends[reached[place] ^ 1]
        most = min(room[step] for step in way)
        if math.isinf(most):
            return None
        for step in way:
            room[step] -= most
            room[step ^ 1] += most


def _reached(
    around: dict[int, list[int]], ends: Sequence[int], room: Sequence[float], start: int
) -> dict[int, int]:
    # Each place with room on the way to it, and the last step there.
    found, places = {start: -1}, [start]
    for place in places:
        for step in around[place]:
            if room[step] > 0 and ends[step] not in found:
                found[ends[step]] = step
                places.append(ends[step])
    return found
