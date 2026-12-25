# Places along a closed row of vertices, counted in vertices: 2.5 is halfway from the third one to
# the next.
import numpy

from .polylines import point_tree

# How finely the row is searched, in parts of its first edge.
_SEARCH = 4
# Over so many places the room between them is evened out.
_CALM, _MOST_ROUNDS = 5, 500
# The share of the mean room that every place gets.
_LEAST_ROOM = 0.25


def dense_loop(loop: numpy.ndarray, spacing: float) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Places along the loop and the vertex each one comes after.
    ahead = numpy.roll(loop, -1, axis=0)
    longest = numpy.linalg.norm(ahead - loop, axis=1).max()
    shares = numpy.linspace(0, 1, int(longest / spacing) + 2)[:-1, None, None]
    places = (loop * (1 - shares) + ahead * shares).reshape(-1, 3)
    return places, numpy.tile(numpy.arange(len(loop)), len(shares))


def on_loop(places: numpy.ndarray, loop: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Where along the loop the nearest place of it is, in vertices, and how far away.
    dense, after = dense_loop(loop, float(numpy.linalg.norm(loop[1] - loop[0])) / _SEARCH)
    tree = point_tree(dense)
    near = after[[tree.find(place)[1] for place in places.tolist()]]
    best, away = numpy.zeros(len(places)), numpy.full(len(places), numpy.inf)
    for step in (-1, 0, 1):
        start = (near + step) % len(loop)
        side = loop[(start + 1) % len(loop)] - loop[start]
        share = ((places - loop[start]) * side).sum(axis=1) / (side**2).sum(axis=1)
        share = numpy.clip(share, 0, 1)
        distance = numpy.linalg.norm(loop[start] + share[:, None] * side - places, axis=1)
        closer = distance < away
        best[closer], away[closer] = (start + share)[closer], distance[closer]
    return best, away


def monotonic(places: numpy.ndarray, loop: numpy.ndarray) -> numpy.ndarray:
    # Where along the loop each place of an outline around it goes, always ahead of the one before.
    count = len(loop)
    found, _ = on_loop(places, loop)
    steps = (numpy.diff(found, append=found[:1]) + count / 2) % count - count / 2
    way = found[0] + numpy.concatenate(([0.0], numpy.cumsum(steps[:-1])))
    # The mean of the least that never goes back seen from either end.
    twice = numpy.concatenate((way - count, way, way + count))
    ahead = numpy.maximum.accumulate(twice)
    behind = numpy.minimum.accumulate(twice[::-1])[::-1]
    even = ((ahead + behind) / 2)[len(way) : 2 * len(way)]
    return _spaced(even, count)


def _spaced(way: numpy.ndarray, count: int) -> numpy.ndarray:
    # Places that fell on the same spot take room from those on either side, until none has less
    # than its share.
    kernel = numpy.ones(_CALM) / _CALM
    around = _CALM // 2
    for _ in range(_MOST_ROUNDS):
        room = numpy.diff(way, append=way[:1] + count)
        if room.min() > _LEAST_ROOM * count / len(way):
            break
        whole = numpy.concatenate((way[-around:] - count, way, way[:around] + count))
        way = numpy.convolve(whole, kernel, mode="valid")
    return way


def places_at(loop: numpy.ndarray, way: numpy.ndarray) -> numpy.ndarray:
    first = numpy.floor(way).astype(int)
    share = (way - first)[:, None]
    return loop[first % len(loop)] * (1 - share) + loop[(first + 1) % len(loop)] * share
