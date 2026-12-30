# The compiled sums and searches of `retopology_engine/native/engine_*.cpp`. Where the library is
# missing everything is done in Python instead: it takes longer and gives the very same numbers.
import ctypes
import os
from collections.abc import Sequence
from itertools import chain

import numpy
from numpy.typing import ArrayLike

from .library import opened

_THREADS = min(8, os.cpu_count() or 1)

_FUNCTIONS = {
    **dict.fromkeys(("triangles_new", "points_new", "roads_new", "crests_new"), ctypes.c_void_p),
    **dict.fromkeys(("triangles_free", "points_free", "roads_free", "crests_take"), None),
    **dict.fromkeys(("triangles_nearest", "triangles_cast", "points_nearest"), ctypes.c_int),
    **dict.fromkeys(("unspoiled", "asked_ways", "settle_springs", "mean_beside"), ctypes.c_int),
    **dict.fromkeys(("distinct_cells", "roads_path", "quad_edges"), ctypes.c_int64),
    **dict.fromkeys(("corner_shapes", "quad_vertex_normals", "folded_vertices"), None),
    **dict.fromkeys(("planned_ways", "walk_rings", "sum_at"), None),
}
LIBRARY = opened("geometry", _FUNCTIONS)


def _at(values: numpy.ndarray | None) -> ctypes.c_void_p | None:
    return None if values is None else values.ctypes.data_as(ctypes.c_void_p)


def _numbers(values: ArrayLike) -> numpy.ndarray:
    return numpy.ascontiguousarray(values, dtype=numpy.float64)


def _indices(values: numpy.ndarray) -> numpy.ndarray:
    return numpy.ascontiguousarray(values, dtype=numpy.int64)


def _finished(done: int) -> None:
    if not done:
        raise MemoryError("Not enough memory for a step of the retopology.")


def _made(handle: int | None) -> ctypes.c_void_p:
    _finished(handle is not None)
    return ctypes.c_void_p(handle)


def _counted(count: int) -> int:
    _finished(count >= 0)
    return count


def exact(values: numpy.ndarray) -> bool:
    # Whether to ask the library: numpy adds up single precision in single precision.
    return LIBRARY is not None and values.dtype == numpy.float64


def summed(count: int, indices: numpy.ndarray, values: numpy.ndarray) -> numpy.ndarray:
    where, values = _indices(indices), _numbers(values)
    total = numpy.empty((count, values.shape[1]))
    sizes = ctypes.c_int64(count), ctypes.c_int64(len(where))
    LIBRARY.sum_at(*sizes, _at(where), ctypes.c_int64(values.shape[1]), _at(values), _at(total))
    return total


def mean_beside(values: numpy.ndarray, pairs: numpy.ndarray) -> numpy.ndarray:
    pairs, values = _indices(pairs), _numbers(values)
    mean = numpy.empty(values.shape)
    sizes = ctypes.c_int64(len(values)), ctypes.c_int64(len(pairs))
    width = ctypes.c_int64(values.shape[1])
    _finished(LIBRARY.mean_beside(*sizes, _at(pairs), width, _at(values), _at(mean)))
    return mean


def corner_shape(corners: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    corners = _numbers(corners)
    normals, sines = numpy.empty((len(corners), 3)), numpy.empty((len(corners), 4))
    LIBRARY.corner_shapes(ctypes.c_int64(len(corners)), _at(corners), _at(normals), _at(sines))
    return normals, sines


def unspoiled(  # noqa: PLR0913, PLR0917 - as in surface_settle.py
    before: numpy.ndarray,
    moved: numpy.ndarray,
    quads: numpy.ndarray,
    shape: tuple[numpy.ndarray, numpy.ndarray],
    limits: tuple[float, float, float, float],
    rounds: int,
) -> tuple[numpy.ndarray, tuple[numpy.ndarray, numpy.ndarray]]:
    quads, before = _indices(quads), _numbers(before)
    moved, shape = numpy.array(moved, dtype=numpy.float64, order="C"), tuple(map(_numbers, shape))
    after = numpy.empty((len(quads), 3)), numpy.empty((len(quads), 4))
    done = LIBRARY.unspoiled(
        ctypes.c_int64(len(before)),
        ctypes.c_int64(len(quads)),
        *map(_at, (quads, before, *shape, _numbers(limits))),
        ctypes.c_int64(rounds),
        *map(_at, (moved, *after)),
    )
    _finished(done)
    return moved, after


def quad_vertex_normals(points: numpy.ndarray, quads: numpy.ndarray) -> numpy.ndarray:
    points, quads = _numbers(points), _indices(quads)
    normals = numpy.empty((len(points), 3))
    sizes = ctypes.c_int64(len(points)), ctypes.c_int64(len(quads))
    LIBRARY.quad_vertex_normals(*sizes, _at(quads), _at(points), _at(normals))
    return normals


def folded_vertices(points: numpy.ndarray, quads: numpy.ndarray) -> numpy.ndarray:
    points, quads, folded = _numbers(points), _indices(quads), numpy.zeros(len(points), dtype=bool)
    LIBRARY.folded_vertices(ctypes.c_int64(len(quads)), _at(quads), _at(points), _at(folded))
    return folded


def planned_ways(  # noqa: PLR0913, PLR0917 - as in surface_align.py
    face: numpy.ndarray,
    directions: numpy.ndarray,
    normals: numpy.ndarray,
    edges: numpy.ndarray,
    up: numpy.ndarray,
    flat: float,
    same: float,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    face, given = _indices(face), [_numbers(each) for each in (directions, normals, edges, up)]
    ways, clear = numpy.empty((len(face), 3)), numpy.empty(len(face), dtype=bool)
    limits = ctypes.c_double(flat), ctypes.c_double(same)
    LIBRARY.planned_ways(
        ctypes.c_int64(len(face)), _at(face), *map(_at, given), *limits, _at(ways), _at(clear)
    )
    return ways, clear


def asked_ways(  # noqa: PLR0913, PLR0917 - as in surface_relax.py
    corners: numpy.ndarray,
    side: numpy.ndarray,
    along: numpy.ndarray,
    to: numpy.ndarray,
    come: numpy.ndarray,
    turn: numpy.ndarray,
    ways: numpy.ndarray,
    up: numpy.ndarray,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    corners, along, turn, ways, up = map(_numbers, (corners, along, turn, ways, up))
    side, to, come = map(_indices, (side, to, come))
    square, straight = numpy.empty((len(ways), 3)), numpy.empty((len(ways), 3))
    done = LIBRARY.asked_ways(
        ctypes.c_int64(len(ways)),
        ctypes.c_int64(len(side) // 4),
        *map(_at, (corners, side, along)),
        ctypes.c_int64(len(to)),
        *map(_at, (to, come, turn, ways, up, square, straight)),
    )
    _finished(done)
    return square, straight


def grid_of(
    quads: numpy.ndarray, count: int
) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    # The edges, the one on each side, how many sides each has and the side across each one.
    quads, sides = _indices(quads), quads.size
    pairs, uses = numpy.empty((sides, 2), dtype=numpy.int64), numpy.empty(sides, dtype=numpy.int64)
    edge, across = numpy.empty((2, sides), dtype=numpy.int64)
    found = LIBRARY.quad_edges(
        ctypes.c_int64(count),
        ctypes.c_int64(len(quads)),
        *map(_at, (quads, pairs, edge, uses, across)),
    )
    _counted(found)
    return pairs[:found].copy(), edge, uses[:found].copy(), across


def settled_springs(  # noqa: PLR0913, PLR0917 - as in surface_springs.py
    points: numpy.ndarray,
    pairs: numpy.ndarray,
    wanted: numpy.ndarray,
    weight: numpy.ndarray,
    goal: numpy.ndarray,
    anchor: numpy.ndarray,
    full: numpy.ndarray,
    steps: int,
    enough: float,
) -> numpy.ndarray:
    pairs, field = _indices(pairs), numpy.array(points, dtype=numpy.float64, order="C")
    given = [_numbers(values) for values in (wanted, weight, goal, anchor, full)]
    done = LIBRARY.settle_springs(
        ctypes.c_int64(len(field)),
        ctypes.c_int64(len(pairs)),
        _at(pairs),
        *map(_at, given),
        ctypes.c_int64(steps),
        ctypes.c_double(enough),
        _at(field),
    )
    _finished(done)
    return field


def told_apart(cells: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    # What numpy.unique tells of rows of three whole numbers from 0 to 2^24: the first of each kind,
    # and which kind every row is.
    cells = _indices(cells)
    first, same = (numpy.empty(len(cells), dtype=numpy.int64) for _ in range(2))
    kinds = LIBRARY.distinct_cells(ctypes.c_int64(len(cells)), *map(_at, (cells, first, same)))
    _counted(kinds)
    return first[:kinds], same


def crests(  # noqa: PLR0913 - as in surface_lines.py
    mesh: tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray],
    sides: Sequence[numpy.ndarray],
    bend: numpy.ndarray,
    direction: numpy.ndarray,
    *,
    limits: Sequence[float],
    aside: numpy.ndarray,
) -> list[tuple[numpy.ndarray, bool]]:
    # `mesh`: the points, the triangles and their normals. `sides`: the two ends of every edge and
    # the edges of each triangle. The points of each line, and whether it closes.
    points, triangles, normals = mesh
    points, normals = (numpy.ascontiguousarray(each) for each in (points, normals))
    first, second, edge_of = map(_indices, sides)
    sizes = numpy.empty(2, dtype=numpy.int64)
    counts = numpy.array((len(points), len(triangles), len(first)), dtype=numpy.int64)
    made = LIBRARY.crests_new(
        points.dtype == numpy.float32,
        *map(_at, (counts, points, _indices(triangles), normals)),
        *map(_at, (_numbers(bend), _numbers(direction), first, second, edge_of)),
        *map(_at, (_numbers(limits), _numbers(aside))),
        _THREADS,
        _at(sizes),
    )
    made = _made(made)
    places, ends = numpy.empty((sizes[0], 3)), numpy.empty(sizes[1], dtype=numpy.int64)
    LIBRARY.crests_take(made, _at(places), _at(ends))
    chains = numpy.split(places, numpy.abs(ends[:-1])) if len(ends) else []
    return list(zip(chains, (ends < 0).tolist(), strict=True))


class NearestSearch:
    def __init__(self, points: numpy.ndarray, triangles: numpy.ndarray) -> None:
        points, triangles = _numbers(points), _indices(triangles)
        sizes = ctypes.c_int64(len(points)), ctypes.c_int64(len(triangles))
        self._free = LIBRARY.triangles_free
        given = sizes[0], _at(points), sizes[1], _at(triangles)
        self._tree = _made(LIBRARY.triangles_new(*given))

    def __del__(self) -> None:
        self._free(self._tree)

    def __call__(
        self,
        places: numpy.ndarray,
        facing: numpy.ndarray | None,
        reach: float,
        least: float,
    ) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]:
        places = _numbers(places)
        facing = None if facing is None else _numbers(facing)
        count = len(places)
        # In single precision, like the vectors of Blender.
        found, ways = (numpy.empty((count, 3), dtype=numpy.float32) for _ in range(2))
        faces, away = numpy.empty(count, dtype=numpy.int32), numpy.empty(count)
        limits = ctypes.c_double(reach), ctypes.c_double(least)
        results = map(_at, (found, ways, faces, away))
        done = LIBRARY.triangles_nearest(
            self._tree,
            ctypes.c_int64(count),
            _at(places),
            _at(facing),
            *limits,
            *results,
            _THREADS,
        )
        _finished(done)
        return found, ways, faces.astype(numpy.int64), away

    def cast(
        self, places: numpy.ndarray, ways: numpy.ndarray, reach: float
    ) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
        places, ways = _numbers(places), _numbers(ways)
        count = len(places)
        facing = numpy.empty((count, 3), dtype=numpy.float32)
        faces, away = numpy.empty(count, dtype=numpy.int32), numpy.empty(count)
        done = LIBRARY.triangles_cast(
            self._tree,
            ctypes.c_int64(count),
            _at(places),
            _at(ways),
            ctypes.c_double(reach),
            *map(_at, (facing, faces, away)),
            _THREADS,
        )
        _finished(done)
        return facing, faces >= 0, away


class PointSearch:
    def __init__(self, points: numpy.ndarray) -> None:
        self._free = LIBRARY.points_free
        given = ctypes.c_int64(len(points)), _at(_numbers(points))
        self._tree = _made(LIBRARY.points_new(*given))

    def __del__(self) -> None:
        self._free(self._tree)

    def __call__(self, places: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
        places = _numbers(places)
        found, away = numpy.empty(len(places), dtype=numpy.int64), numpy.empty(len(places))
        count, answers = ctypes.c_int64(len(places)), map(_at, (found, away))
        _finished(LIBRARY.points_nearest(self._tree, count, _at(places), *answers, _THREADS))
        return found, away


def rows(neighbours: Sequence[Sequence[int]]) -> tuple[numpy.ndarray, numpy.ndarray]:
    first = numpy.concatenate(([0], numpy.cumsum([len(beside) for beside in neighbours])))
    return first, numpy.fromiter(chain.from_iterable(neighbours), numpy.int64, int(first[-1]))


class PathSearch:
    def __init__(self, points: numpy.ndarray, rows: tuple[numpy.ndarray, numpy.ndarray]) -> None:
        # `rows`: where the neighbours of each vertex start, and all of them.
        self._free, count = LIBRARY.roads_free, len(rows[0]) - 1
        given = _numbers(points), *map(_indices, rows)
        places = map(_at, given)
        self._roads = _made(LIBRARY.roads_new(ctypes.c_int64(count), *places))
        self._path = numpy.empty(count, dtype=numpy.int64)

    def __del__(self) -> None:
        self._free(self._roads)

    def __call__(
        self, start: int, goal: int, costs: numpy.ndarray, visits: int
    ) -> list[int] | None:
        ends, most = map(ctypes.c_int64, (start, goal)), ctypes.c_int64(visits)
        path = self._path
        steps = LIBRARY.roads_path(self._roads, *ends, _at(_numbers(costs)), most, _at(path))
        return path[len(path) - steps :].tolist() if _counted(steps) else None


def ring_walks(  # noqa: PLR0913 - as in surface_walks.py
    steps: int,
    *,
    corners: numpy.ndarray,
    sides: numpy.ndarray,
    outward: numpy.ndarray,
    normals: numpy.ndarray,
    directions: numpy.ndarray,
    beyond: numpy.ndarray,
    faces: numpy.ndarray,
    origin: numpy.ndarray,
    headings: numpy.ndarray,
    rule: tuple[float, ...],
) -> list[tuple[float, int, int, numpy.ndarray]]:
    # The walks that come back: the cost, which one, at which step and the places on the way.
    surface = [_numbers(values) for values in (corners, sides, outward, normals, directions)]
    beyond, limits = _indices(beyond), numpy.array(rule, dtype=numpy.float64)

    def walked(
        chosen: numpy.ndarray, room: numpy.ndarray | None, trail: numpy.ndarray | None
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        starts, places, ways = _indices(faces[chosen]), origin[chosen], headings[chosen]
        places, ways = _numbers(places), _numbers(ways)
        ends, costs = numpy.empty(len(chosen), dtype=numpy.int64), numpy.empty(len(chosen))
        LIBRARY.walk_rings(
            ctypes.c_int64(len(chosen)),
            ctypes.c_int64(steps),
            *map(_at, (*surface, beyond, starts, places, ways, limits, ends, costs, room, trail)),
        )
        return ends, costs

    ends, costs = walked(numpy.arange(len(faces)), None, None)
    back = numpy.flatnonzero(ends >= 0)
    back = back[numpy.argsort(ends[back], kind="stable")]
    room = numpy.concatenate(([0], numpy.cumsum(ends[back] + 1)))
    trail = numpy.empty((room[-1], 3))
    walked(back, room, trail)
    return [
        (float(costs[walk]), int(walk), int(ends[walk]), trail[room[at] : room[at + 1]])
        for at, walk in enumerate(back.tolist())
    ]
