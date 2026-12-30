# How far the rows of a mesh are from closed level loops, to choose between layouts of one surface.
import numpy

from .surface_grid import Grid, following, lengths_of, preceding
from .surface_topology import connected_labels

# A row this many times as wide as the one beside it is a step the eye sees.
_STEP = 2.0
# How many quads a vertex where four do not meet disturbs.
_AROUND = 4
# What a quad of a row that winds beside itself counts for.
_HELIX, _DETOUR = 2.0, 0.5


def winding(grid: Grid) -> float:
    # The quads whose row runs beside itself. One that goes the same way there is a helix around a
    # tube, where loops should close; one that comes back is only a detour.
    sides = numpy.arange(grid.quads.size)
    onward = grid.across[following(following(sides))]
    goes = onward >= 0
    # Every row is there twice, once each way.
    row = connected_labels(len(sides), sides[goes], onward[goes])
    beside, ahead = grid.across, row[preceding(sides)]
    found = 0.0
    for worth, there in ((_HELIX, following(beside)), (_DETOUR, preceding(beside))):
        same = (beside >= 0) & (ahead == row[there])
        found += worth * int(same.reshape(-1, 4).any(axis=1).sum())
    return found


def disorder(points: numpy.ndarray, quads: numpy.ndarray) -> float:
    # In shares of the quads: those of winding rows, those around irregular vertices and those
    # beside a sudden change of width.
    grid = Grid.of(quads, len(points))
    irregular = (grid.extra != 0) & (grid.valence > 0)
    lengths, sides = lengths_of(points, grid), numpy.arange(quads.size)
    edge = grid.edge.ravel()
    wide = lengths[edge[following(sides)]] + lengths[edge[preceding(sides)]]
    inner = grid.across >= 0
    steps = wide[inner] > _STEP * wide[grid.across[inner]]
    flaws = winding(grid) + _AROUND * int(irregular.sum()) + int(steps.sum()) * 2
    return flaws / len(quads)
