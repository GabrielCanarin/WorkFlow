# Where thinner rows of quads go on past the corner they were made for, they and the ones around
# them share the room.
import numpy

from .surface_grid import Grid, lengths_of
from .surface_support import Supported, rungs
from .surface_topology import grown, neighbour_mean, quad_vertex_normals

# How often a strip is split at most.
_MOST_SPLITS = 2
# Past its corners a row that is narrower than this, in quads, takes room from so many others on
# each side of it, and all of it so many quads further on.
_NARROW, _GIVING, _FULLY, _NEW = 0.75, 8, 5, 0.95
_EASED_RINGS, _EASED_BLUR = 3, 10
# As a cosine: where the faces around a vertex turn more than this from it, it holds the shape.
_FLAT = 0.85


def eased(mesh: Supported, side: float, old: int) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Where the rows that were split beside a corner go on without it, they and the ones around them
    # share the room. The vertices before `old` were there already. Also the vertices that moved.
    points, count = mesh.points, len(mesh.points)
    grid = Grid.of(mesh.quads, count)
    lengths, seated = lengths_of(points, grid), _bent(points, mesh.quads)
    seated[[vertex for row in mesh.rows for vertex in row.vertices]] = True
    past = _steps_past(grid, _beside(grid, rungs(grid, mesh.rows)[1], old))
    narrow = _split(grid, old) & (past > 0) & (lengths < _NARROW * side)
    edges, first = numpy.unique(grid.edge.ravel(), return_index=True)
    total, met = numpy.zeros_like(points), numpy.zeros(count)
    for start in first[narrow[edges] & (grid.uses[edges] == 2)].tolist():
        ahead, behind = (
            _straight(grid, seated, begin) for begin in (start, int(grid.across[start]))
        )
        path = numpy.array([*reversed(behind), *ahead])
        if len(path) < 4 or len(set(path.tolist())) < len(path):
            continue
        way = points[path]
        along = numpy.concatenate(([0.0], numpy.linalg.norm(numpy.diff(way, axis=0), axis=1)))
        along = numpy.cumsum(along)
        share = min(1.0, past[grid.edge.ravel()[start]] / _FULLY)
        wanted = along + share * (numpy.linspace(0, along[-1], len(path)) - along)
        places = numpy.stack([numpy.interp(wanted, along, way[:, axis]) for axis in range(3)], 1)
        numpy.add.at(total, path, places - way)
        numpy.add.at(met, path, 1)
    shift = total / numpy.maximum(met, 1)[:, None]
    near = grown(met > 0, grid.pairs, _EASED_RINGS) & ~seated
    for _ in range(_EASED_BLUR):
        even = (shift + neighbour_mean(shift, grid.pairs)) / 2
        shift = numpy.where(near[:, None], even, 0)
    return points + shift, near


def _bent(points: numpy.ndarray, quads: numpy.ndarray) -> numpy.ndarray:
    corners = points[quads]
    facing = numpy.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])
    facing /= numpy.maximum(numpy.linalg.norm(facing, axis=1), 1e-20)[:, None]
    least = numpy.ones(len(points))
    turned = numpy.einsum("ijk,ik->ij", quad_vertex_normals(points, quads)[quads], facing)
    numpy.minimum.at(least, quads.ravel(), turned.ravel())
    return least < _FLAT


def _split(grid: Grid, old: int) -> numpy.ndarray:
    # The rungs of the strips that came from a split: each of them has a new vertex.
    new = (grid.pairs >= old).any(axis=1)
    return (numpy.bincount(grid.row, new) >= _NEW * numpy.bincount(grid.row))[grid.row]


def _beside(grid: Grid, starts: numpy.ndarray, old: int) -> numpy.ndarray:
    # The rungs that go from a corner, with those beyond the new vertices on their way.
    edges, beside = grid.edge.ravel(), starts.any(axis=1)
    sides = numpy.flatnonzero(starts[edges, (grid.pairs[edges, 1] == grid.start).astype(int)])
    for _ in range(_MOST_SPLITS):
        sides = grid.straight_on[sides[grid.end[sides] >= old]]
        sides = sides[sides >= 0]
        beside[edges[sides]] = True
    return beside


def _steps_past(grid: Grid, across: numpy.ndarray) -> numpy.ndarray:
    # How many quads each rung is from the last one beside a corner.
    first, second = grid.edge[:, :2].T.ravel(), grid.edge[:, 2:].T.ravel()
    steps = numpy.where(across, 0, _FULLY)
    for _ in range(_FULLY):
        nearest = steps.copy()
        numpy.minimum.at(nearest, first, steps[second] + 1)
        numpy.minimum.at(nearest, second, steps[first] + 1)
        steps = nearest
    return steps


def _straight(grid: Grid, seated: numpy.ndarray, start: int) -> list[int]:
    # The vertices from the end of a side on, up to a corner.
    path, side = [int(grid.end[start])], start
    while len(path) <= _GIVING and not seated[path[-1]]:
        side = int(grid.straight_on[side])
        if side < 0:
            break
        path.append(int(grid.end[side]))
    return path
