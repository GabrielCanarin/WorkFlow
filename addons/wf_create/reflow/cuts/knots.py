# On a tip, such as the end of a finger, the engine can leave a knot: dozens of tiny quads inside a
# ring of a few edges. The fewest quads that close the ring take their place.
from collections.abc import Iterator

import numpy

from ...services.surface_fit import folded_vertices
from ...services.surface_gaps import border_loops
from ...services.surface_topology import connected_labels
from ..quad_mesh import QuadMesh, edge_uses
from ..rings.squared import squares_of
from ..rows.made_mesh import without_loose

# Of the edges in the middle: a quad with smaller ones on the mean is tiny.
_TINY = 0.3
# Around a knot there are at most so many edges, and a quad with so many of its own there is in it.
_RING, _WITHIN = 8, 3


def without_knots(mesh: QuadMesh) -> QuadMesh:
    while (closed := _with_one_less(mesh)) is not None:
        mesh = closed
    return mesh


def _with_one_less(mesh: QuadMesh) -> QuadMesh | None:
    for knot in _knots(mesh):
        loops = border_loops(mesh.quads[knot])
        if len(loops) != 1 or len(loops[0]) > _RING:
            continue
        for lid in _lids(mesh.points, numpy.array(loops[0][::-1])):
            closed = QuadMesh(mesh.points, numpy.concatenate((mesh.quads[~knot], lid)))
            if len(lid) < knot.sum() and _is_sound(closed, mesh):
                return without_loose(closed)
    return None


def _knots(mesh: QuadMesh) -> Iterator[numpy.ndarray]:
    # Which quads are in it: the tiny ones that hang together over their edges, and what is between.
    corners = mesh.points[mesh.quads]
    lengths = numpy.linalg.norm(corners - numpy.roll(corners, 1, axis=1), axis=2)
    tiny = numpy.flatnonzero(lengths.mean(axis=1) < _TINY * numpy.median(lengths))
    sides = _sides(mesh)
    order = numpy.argsort(sides[tiny], axis=None, kind="stable")
    names = sides[tiny].ravel()[order]
    pairs = numpy.stack((order[:-1], order[1:]))[:, names[1:] == names[:-1]] // 4
    group = connected_labels(len(tiny), *pairs)
    for number in numpy.unique(group).tolist():
        knot = numpy.zeros(len(mesh.quads), dtype=bool)
        knot[tiny[group == number]] = True
        yield knot | (numpy.isin(sides, sides[knot]).sum(axis=1) >= _WITHIN)


def _sides(mesh: QuadMesh) -> numpy.ndarray:
    # The name of every edge, the same for both quads that have it.
    ends = numpy.sort(numpy.stack((mesh.quads, numpy.roll(mesh.quads, -1, axis=1)), axis=2), axis=2)
    return ends[..., 0] * len(mesh.points) + ends[..., 1]


def _lids(points: numpy.ndarray, loop: numpy.ndarray) -> list[numpy.ndarray]:
    # Every row of quads from side to side that closes it, the squarest first.
    half, lids = len(loop) // 2, []
    for start in range(half if half > 2 else 1):
        around = numpy.roll(loop, -start)
        one, other = around[:half], around[half:][::-1]
        lids.append(numpy.stack((one[:-1], one[1:], other[1:], other[:-1]), axis=1))
    return sorted(lids, key=lambda lid: float(squares_of(points[lid]).off.max()))


def _is_sound(closed: QuadMesh, before: QuadMesh) -> bool:
    folded, already = (folded_vertices(each.points, each.quads) for each in (closed, before))
    return not (folded & ~already).any() and bool(edge_uses(closed.quads)[1].max() <= 2)
