# The parts of a mesh that was cut, each with quads of its own, made to fit: along every cut both
# sides have the same vertices in the same places, exactly on it.
from collections.abc import Sequence
from dataclasses import replace

import numpy

from ...core.mirror import Plane
from ...services.polylines import Line, point_tree, reflected
from ...services.sections import CutSeam
from ...services.surface_topology import Walls, connected_labels
from ..quad_mesh import QuadMesh
from .bands import Band, laid
from .beside import beside, other_side, stays_alike
from .borders import (
    Part,
    border_along,
    crossing,
    with_count,
    with_even_borders,
    without_notches,
)
from .corners import with_corners
from .flat_corners import without_flat_corners, without_split_quads
from .patches import Patch, around, filled
from .rail import Rail
from .relaxed import relaxed

# A part with fewer rows than this between its cuts gives way to the one on the other side.
_DEEP = 12.0
_FEWEST = 4


class _Fitting:
    def __init__(self, parts: Sequence[Part | Band | Patch], seams: Sequence[CutSeam]) -> None:
        self.parts, self._seams = list(parts), seams
        for number, part in enumerate(parts):
            if isinstance(part, Part):
                self.parts[number] = _ready(part, self._cuts_of(number))
        # By cut the vertices that the sides of it had, and how much each side counts.
        self._before: dict[int, tuple[list[numpy.ndarray], list[float]]] = {}
        # Where the vertices of every cut go, and which ones of each part those are.
        self._places: dict[int, numpy.ndarray] = {}
        self._rims: dict[int, list[tuple[list[int], numpy.ndarray]]] = {}

    def _of(self, number: int) -> list[int]:
        return [at for at, seam in enumerate(self._seams) if number in seam.parts]

    def _cuts_of(self, number: int) -> list[Line]:
        return [self._seams[at].line for at in self._of(number)]

    def fit(self) -> None:
        for row in self._rows():
            count, along = self._count(row), None
            for at in row:
                along = self._meet(at, along, count)

    def _rows(self) -> list[list[int]]:
        # The cuts on both sides of a band have as many vertices, one across from the other.
        bands = [self._of(at) for at, part in enumerate(self.parts) if isinstance(part, Band)]
        for at, part in enumerate(self.parts):
            if isinstance(part, Patch) and part.along is not None:
                bands.append([self._of(at)[place] for place in part.along])
        pairs = numpy.array(bands, dtype=numpy.int64).reshape(-1, 2)
        labels = connected_labels(len(self._seams), *pairs.T)
        rows = []
        for label in numpy.unique(labels):
            row, left = [], numpy.flatnonzero(labels == label).tolist()
            # From one end of a row of bands to the other.
            left.sort(key=lambda at: int((pairs == at).sum()))
            while left:
                near = [at for at in left if row and {row[-1], at} in map(set, bands)]
                row.append((near or left)[0])
                left.remove(row[-1])
            rows.append(row)
        return rows

    def _count(self, row: Sequence[int]) -> int | None:
        # None where only small pieces have those cuts.
        sides = [
            (number, self._seams[at].line)
            for at in row
            for number in dict.fromkeys(self._seams[at].parts)
            if isinstance(self.parts[number], Part)
        ]
        if not sides:
            return None
        # The one with the least room goes first, and the others take what it came to.
        sides.sort(key=lambda side: len(self.parts[side[0]].mesh.quads))
        places = self._agreed(row, sides)
        for number, line in sides:
            self.parts[number] = beside(self.parts[number], line, self._cuts_of(number), places)
            mesh = self.parts[number].mesh
            places = mesh.points[border_along(mesh, line)]
        for number, line in sides[:-1]:
            self.parts[number] = with_count(self.parts[number], line, len(places))
        return len(places)

    def _agreed(self, row: Sequence[int], sides: Sequence[tuple[int, Line]]) -> numpy.ndarray:
        # The places all of them can have: as many as they have on the mean, and as crowded.
        parts = [self.parts[number] for number, _ in sides]
        places = [
            part.mesh.points[border_along(part.mesh, line)]
            for part, (_, line) in zip(parts, sides, strict=True)
        ]
        counts = [len(each) for each in places]
        deep = [
            min(len(part.mesh.quads) / count, _DEEP)
            for part, count in zip(parts, counts, strict=True)
        ]
        for at in row:
            self._before[at] = places, deep
        mean = numpy.exp(numpy.average(numpy.log(counts), weights=deep))
        line = sides[0][1]
        # What is alike on both sides of the mirror stays odd or even.
        alike = [stays_alike(part, own) for part, (_, own) in zip(parts, sides, strict=True)]
        odd = 0 if line.closed else counts[alike.index(True) if any(alike) else 0] % 2
        count = max(2 * round((mean - odd) / 2) + odd, _FEWEST - odd)
        rail = Rail.of(line, parts[0].quad)
        crowd = rail.crowd([rail.nearest(each) for each in places], deep)
        return rail.at(rail.crowded(crowd, count))

    def _meet(self, at: int, across: numpy.ndarray | None, count: int | None) -> numpy.ndarray:
        # across: the places on the other side of a band. count: how many vertices go on this cut.
        seam = self._seams[at]
        quad = min(self.parts[number].quad for number in seam.parts)
        rail, borders = Rail.of(seam.line, quad), self._borders(seam)
        if across is not None and rail.runs_back(rail.nearest(across)):
            rail = Rail.of(replace(seam.line, points=seam.line.points[::-1]), quad)
        along = [] if across is None else [rail.nearest(across)]
        along += [self._run_along(rail, number, border) for number, border in borders]
        if not along:
            # Only small pieces have it.
            places, wanted = rail.evenly(count or max(2 * round(rail.length / quad / 2), 2)), []
        elif len(set(map(len, along))) == 1:
            places = self._shared(at, rail, along, borders)
            wanted = [places] * len(borders)
        else:
            # Nothing better is left than both of them on the cut.
            wanted = [rail.at(way) for way in along[-len(borders) :]]
            places = wanted[0]
        for (number, border), own in zip(borders, wanted, strict=True):
            self._rims.setdefault(number, []).extend(
                _both_sides(self.parts[number], seam, border, own)
            )
        self._places[at] = places
        return places

    def _run_along(self, rail: Rail, number: int, border: list[int]) -> numpy.ndarray:
        # How far along the cut each vertex of the border is, which is turned to run the same way.
        way = rail.nearest(self.parts[number].mesh.points[border])
        if not rail.runs_back(way):
            return way
        border.reverse()
        return way[::-1]

    def _shared(
        self,
        at: int,
        rail: Rail,
        along: Sequence[numpy.ndarray],
        borders: Sequence[tuple[int, list[int]]],
    ) -> numpy.ndarray:
        # The places for all of them, and every border starts at the first one.
        seam, (before, deep) = self._seams[at], self._before[at]
        crowd = rail.crowd([rail.nearest(each) for each in before], deep)
        shifts, even = rail.shared(along, crowd)
        for (_, border), shift in zip(borders, shifts[len(along) - len(borders) :], strict=True):
            border[:] = border[shift:] + border[:shift]
        places = rail.at(even)
        if any(_crossed(self.parts[number], seam.line) for number in seam.parts):
            return _alike(places, self.parts[seam.parts[0]].mirror)
        return places

    def _borders(self, seam: CutSeam) -> list[tuple[int, list[int]]]:
        found = []
        for side, number in enumerate(seam.parts):
            part = self.parts[number]
            if isinstance(part, Part):
                other = side == 1 and seam.parts[0] == number
                found.append((number, border_along(part.mesh, seam.line, other=other)))
        return found

    def made(self, number: int, walls: Walls) -> QuadMesh | None:
        part = self.parts[number]
        if isinstance(part, Band):
            first, second = (self._places[at] for at in self._of(number))
            return laid(part, first, second) if len(first) == len(second) else None
        if isinstance(part, Patch):
            cuts = self._of(number)
            lines = [self._seams[at].line for at in cuts]
            return filled(part, around(part, [self._places[at] for at in cuts], lines))
        rims = self._rims.get(number, [])
        if not rims:
            return part.mesh
        rim = numpy.concatenate([border for border, _ in rims])
        return relaxed(part, rim, numpy.concatenate([places for _, places in rims]), walls)


def fitted(
    parts: Sequence[Part | Band | Patch], walls: Sequence[Walls], seams: Sequence[CutSeam]
) -> list[QuadMesh | None]:
    # walls: the surface of each part. None for a band or a patch that could not be filled.
    fitting = _Fitting(parts, seams)
    fitting.fit()
    return [fitting.made(number, own) for number, own in enumerate(walls)]


def _ready(part: Part, lines: Sequence[Line]) -> Part:
    part = replace(part, mesh=without_split_quads(part.mesh))
    for line in lines:
        part = without_notches(part, line)
    part = with_corners(with_even_borders(part, lines), lines)
    return without_flat_corners(part, lines) if lines else part


def _crossed(part: Part | Band, line: Line) -> bool:
    return part.mirror is not None and crossing(line, part.mirror, part.quad)


def _both_sides(
    part: Part, seam: CutSeam, border: list[int], places: numpy.ndarray
) -> list[tuple[list[int], numpy.ndarray]]:
    if part.mirror is None or _crossed(part, seam.line):
        return [(border, places)]
    twins = other_side(part, seam.line, border)
    return [(border, places), (twins, reflected(places, part.mirror))]


def _alike(places: numpy.ndarray, mirror: Plane) -> numpy.ndarray:
    # As good as alike on both sides of the mirror already.
    twins = point_tree(places).nearest(reflected(places, mirror))[0]
    return (places + reflected(places[twins], mirror)) / 2
