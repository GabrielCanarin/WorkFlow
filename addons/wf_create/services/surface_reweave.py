# Takes out the irregular vertices the shape does not need. The quads around some of them are
# replaced, inside the same outline, by the ones that meet in as few as possible. Nothing outside
# the outline changes, and the new quads must lie as close to the surface as the old ones.
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy
from mathutils.bvhtree import BVHTree

from ..core.quad_fillings import Filling, filled, fillings
from .surface_quadrics import Quadrics
from .surface_topology import cross, quad_edges, quad_vertex_normals, unit

# The most quads replaced at once, and past how many no larger patch is tried once one was good.
_LARGEST, _LARGE = 50, 30
_NEIGHBOURS, _WAYS = 6, 2
_ROUNDS, _EASING, _STEP = 4, 4, 0.6
# The least a patch may leave an irregular vertex for, by its number of sides.
_FEWEST = {2: 2, 3: 1, 4: 0, 5: 1, 6: 2}
# How far from the surface the new quads may be, in quads, and beside what the old ones were.
_FAR, _FARTHER, _MOST = 0.25, 1.6, 95
# How far from them the old ones may be left: more, and a point would be cut off.
_CUT = 0.5
# The sine of the sharpest corner, how far a quad may turn from the surface, and how much less
# square, in the mean cosine of the corners, the new quads may be.
_SHARP, _TURN, _SLANT = 0.35, 0.3, 0.1
_LONGEST = 3.0

# The place of the surface nearest to one, and the way it faces there.
OnSurface = Callable[[numpy.ndarray], tuple[numpy.ndarray, numpy.ndarray]]


@dataclass(frozen=True)
class _Patch:
    quads: frozenset[int]
    # The vertices along its outline, from a corner, and where the corners are among them.
    outline: list[int]
    corners: list[int]
    inside: list[int]
    irregular: int


@dataclass(frozen=True)
class _Woven:
    patch: _Patch
    # The new quads by place in `points`, where the outline comes first.
    quads: numpy.ndarray
    points: numpy.ndarray
    gain: int


class Cloth:
    def __init__(
        self,
        points: numpy.ndarray,
        quads: numpy.ndarray,
        quadrics: Quadrics,
        on_surface: OnSurface,
    ) -> None:
        self.points = list(points)
        self.quads = dict(enumerate(map(tuple, quads.tolist())))
        self.quadrics = quadrics
        self._on_surface = on_surface
        self._around: list[set[int]] = [set() for _ in self.points]
        for name, quad in self.quads.items():
            for vertex in quad:
                self._around[vertex].add(name)
        self._following = len(self.quads)
        self._rim = {
            vertex
            for vertex, quads_here in enumerate(self._around)
            if len(self._beside(vertex)) != len(quads_here)
        }
        self._refused: set[frozenset[int]] = set()

    def reweave(self) -> None:
        for _ in range(_ROUNDS):
            better = False
            for vertex in [name for name in range(len(self.points)) if self._irregular(name)]:
                woven = self._best(vertex) if self._irregular(vertex) else None
                if woven:
                    self._replace(woven)
                    better = True
            if not better:
                break

    def _beside(self, vertex: int) -> set[int]:
        found = set()
        for name in self._around[vertex]:
            quad = self.quads[name]
            corner = quad.index(vertex)
            found |= {quad[corner - 1], quad[(corner + 1) % 4]}
        return found

    def _irregular(self, vertex: int) -> bool:
        return vertex not in self._rim and len(self._around[vertex]) not in {0, 4}

    def _best(self, vertex: int) -> _Woven | None:
        best, most, tried = None, 0.0, set()
        for patch in self._patches(vertex):
            if patch.quads in self._refused or patch.quads in tried:
                continue
            tried.add(patch.quads)
            woven = self._woven(patch)
            if woven is None:
                self._refused.add(patch.quads)
                continue
            worth = woven.gain / len(patch.quads) ** 0.3
            if worth > most:
                best, most = woven, worth
            if len(patch.quads) > _LARGE:
                break
        return best

    def _patches(self, vertex: int) -> Iterator[_Patch]:
        # Larger and larger around it, and at each size also as far as the irregular ones nearby.
        chosen = frozenset(self._around[vertex])
        while patch := self._patch(chosen):
            yield patch
            within = set(patch.inside)
            near = {
                other
                for place in patch.outline
                for other in (*self._beside(place), place)
                if other not in within and self._irregular(other)
            }
            for other in sorted(near)[:_NEIGHBOURS]:
                if wider := self._patch(patch.quads | self._around[other]):
                    yield wider
            chosen = patch.quads.union(
                *(self._around[place] for place in patch.outline if place not in self._rim)
            )
            if chosen == patch.quads:
                return

    def _patch(self, chosen: frozenset[int]) -> _Patch | None:
        # With the quads that fill the notches of its outline.
        while len(chosen) <= _LARGEST:
            outline = self._outline(chosen)
            if outline is None:
                return None
            uses = [len(self._around[vertex] & chosen) for vertex in outline]
            notches = [vertex for vertex, use in zip(outline, uses, strict=True) if use > 2]
            if not notches:
                return self._closed(chosen, outline, uses)
            if any(vertex in self._rim for vertex in notches):
                return None
            chosen = chosen.union(*(self._around[vertex] for vertex in notches))
        return None

    def _outline(self, chosen: frozenset[int]) -> list[int] | None:
        sides = {
            side
            for name in chosen
            for quad in (self.quads[name],)
            for side in zip(quad, quad[1:] + quad[:1], strict=True)
        }
        rim = [(start, end) for start, end in sides if (end, start) not in sides]
        following = dict(rim)
        # Quads that face the other way, or more than two at an edge, leave no whole outline.
        whole = len(sides) == 4 * len(chosen) and len(following) == len(rim)
        if not rim or not whole or set(following) != set(following.values()):
            return None
        outline = [next(iter(following))]
        while (after := following[outline[-1]]) != outline[0]:
            outline.append(after)
        return outline if len(outline) == len(following) else None

    def _closed(self, chosen: frozenset[int], outline: list[int], uses: list[int]) -> _Patch | None:
        vertices = {vertex for name in chosen for vertex in self.quads[name]}
        inside = sorted(vertices - set(outline))
        # A disc has one vertex more than it has edges without quads.
        edges = (4 * len(chosen) + len(outline)) // 2
        corners = [place for place, use in enumerate(uses) if use == 1]
        if len(vertices) - edges + len(chosen) != 1 or not corners:
            return None
        if any(vertex in self._rim for vertex in inside):
            return None
        first = corners[0]
        return _Patch(
            chosen,
            outline[first:] + outline[:first],
            [corner - first for corner in corners],
            inside,
            sum(map(self._irregular, inside)),
        )

    def _woven(self, patch: _Patch) -> _Woven | None:
        if patch.irregular <= _FEWEST.get(len(patch.corners), patch.irregular):
            return None
        around = len(patch.outline)
        lengths = tuple(
            end - start
            for start, end in zip(patch.corners, [*patch.corners[1:], around], strict=True)
        )
        ways = [way for way in fillings(lengths) if way.irregular < patch.irregular]
        if not ways:
            return None
        names = patch.outline + patch.inside
        place = {name: index for index, name in enumerate(names)}
        old = numpy.array([[place[name] for name in self.quads[quad]] for quad in patch.quads])
        points = numpy.array([self.points[name] for name in names])
        flat = _flattened(points[:around], old, len(names))
        before = _Shape.of(points[old])
        best, best_score = None, numpy.inf
        ways.sort(key=lambda way: _imbalance(way, lengths, flat[:around]))
        for way in ways[:_WAYS]:
            quads, added = filled(lengths, way)
            quads = numpy.array(quads)
            if self._joins_twice(patch.outline, quads):
                continue
            laid = _flattened(points[:around], quads, around + added)[around:]
            placed = numpy.concatenate((points[:around], _lifted(laid, flat, old, points)))
            placed = self._eased(placed, quads, around)
            after = _Shape.of(placed[quads])
            if after.sharpest < min(_SHARP, before.sharpest) or after.slant >= best_score:
                continue
            if after.slant > before.slant + _SLANT or after.longest > max(
                before.longest, _LONGEST * before.edge
            ):
                continue
            if self._stays_close(placed[quads], after, points[old], before):
                best = _Woven(patch, quads, placed, patch.irregular - way.irregular)
                best_score = after.slant
        return best

    def _joins_twice(self, outline: list[int], quads: numpy.ndarray) -> bool:
        # A new edge from side to side may be there already, on the way around the outside.
        around = len(outline)
        edges = quad_edges(quads)
        crossing = edges[(edges < around).all(axis=1)]
        crossing = crossing[~numpy.isin(crossing[:, 1] - crossing[:, 0], (1, around - 1))]
        return any(outline[other] in self._beside(outline[one]) for one, other in crossing.tolist())

    def _eased(self, points: numpy.ndarray, quads: numpy.ndarray, fixed: int) -> numpy.ndarray:
        edges = quad_edges(quads)
        degree = numpy.bincount(edges.ravel(), minlength=len(points))[fixed:, None]
        for _ in range(_EASING):
            total = numpy.zeros_like(points)
            for one, other in (edges.T, edges.T[::-1]):
                numpy.add.at(total, one, points[other])
            wanted = (1 - _STEP) * points[fixed:] + _STEP * total[fixed:] / degree
            facing = quad_vertex_normals(points, quads)[fixed:]
            # The other wall of a thin sheet may be the nearest.
            found, along = self._on_surface(wanted)
            same = (along * facing).sum(axis=1) > 0
            points[fixed:] = numpy.where(same[:, None], found, wanted)
        return points

    def _stays_close(
        self, new: numpy.ndarray, after: "_Shape", old: numpy.ndarray, before: "_Shape"
    ) -> bool:
        away, turned = self._away(new, after.normals)
        if away > _FAR or turned < _TURN:
            old_away, old_turned = self._away(old, before.normals)
            if away > max(_FAR, _FARTHER * old_away) or turned < min(_TURN, old_turned):
                return False
        # And back: a point that is cut off is near nothing of what is left.
        left = BVHTree.FromPolygons(
            new.reshape(-1, 3).tolist(), numpy.arange(4 * len(new)).reshape(-1, 4).tolist()
        )
        places = numpy.concatenate((old.reshape(-1, 3), old.mean(axis=1)))
        gone = [left.find_nearest(place)[3] for place in places.tolist()]
        return max(gone) <= _CUT

    def _away(self, corners: numpy.ndarray, normals: numpy.ndarray) -> tuple[float, float]:
        # How far most of the quads are from the surface, and how well the worst one faces its way.
        ahead = numpy.roll(corners, -1, axis=1)
        middle = corners.mean(axis=1, keepdims=True)
        places = numpy.concatenate((middle, (corners + ahead) / 2), axis=1)
        facing = numpy.repeat(normals, places.shape[1], axis=0)
        flat = places.reshape(-1, 3)
        found, along = self._on_surface(flat)
        away = numpy.linalg.norm(found - flat, axis=1)
        return float(numpy.percentile(away, _MOST)), float((along * facing).sum(axis=1).min())

    def _replace(self, woven: _Woven) -> None:
        patch, around = woven.patch, len(woven.patch.outline)
        first = len(self.points)
        added = list(range(first, first + len(woven.points) - around))
        self.points += list(woven.points[around:])
        self._around += [set() for _ in added]
        self.quadrics.hand_over(
            numpy.array(patch.inside, dtype=int),
            numpy.array([self.points[name] for name in patch.inside]),
            woven.points[around:],
        )
        for name in patch.quads:
            for vertex in self.quads.pop(name):
                self._around[vertex].discard(name)
        names = patch.outline + added
        for quad in woven.quads.tolist():
            self.quads[self._following] = tuple(names[place] for place in quad)
            for place in quad:
                self._around[names[place]].add(self._following)
            self._following += 1


@dataclass(frozen=True)
class _Shape:
    normals: numpy.ndarray
    sharpest: float
    # The mean cosine of the corners: 0 when all are square.
    slant: float
    edge: float
    longest: float

    @classmethod
    def of(cls, corners: numpy.ndarray) -> "_Shape":
        normals = unit(cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1]))
        ahead = numpy.roll(corners, -1, axis=1) - corners
        lengths = numpy.maximum(numpy.linalg.norm(ahead, axis=2), 1e-20)
        ahead /= lengths[:, :, None]
        behind = numpy.roll(ahead, 1, axis=1)
        sines = numpy.einsum("nij,nj->ni", numpy.cross(behind, ahead), normals)
        slant = numpy.abs((behind * ahead).sum(axis=2)).mean()
        return cls(
            normals, float(sines.min()), float(slant), float(lengths.mean()), float(lengths.max())
        )


def _flattened(outline: numpy.ndarray, quads: numpy.ndarray, count: int) -> numpy.ndarray:
    # The outline goes around a circle and every other vertex in the middle of those beside it,
    # which never folds.
    around = len(outline)
    steps = numpy.linalg.norm(numpy.roll(outline, -1, axis=0) - outline, axis=1)
    angles = 2 * numpy.pi * (numpy.cumsum(steps) - steps) / max(steps.sum(), 1e-20)
    flat = numpy.zeros((count, 2))
    flat[:around] = numpy.column_stack((numpy.cos(angles), numpy.sin(angles)))
    if count > around:
        one, other = quad_edges(quads).T
        beside = numpy.zeros((count, count))
        beside[one, other] = beside[other, one] = 1
        pull = numpy.diag(beside.sum(axis=1)) - beside
        flat[around:] = numpy.linalg.solve(
            pull[around:, around:], beside[around:, :around] @ flat[:around]
        )
    return flat


def _lifted(
    places: numpy.ndarray, flat: numpy.ndarray, quads: numpy.ndarray, points: numpy.ndarray
) -> numpy.ndarray:
    # From the flat patch to the same place of the real one.
    triangles = numpy.concatenate((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))
    start = flat[triangles[:, 0]]
    sides = numpy.stack((flat[triangles[:, 1]] - start, flat[triangles[:, 2]] - start), axis=2)
    whole = numpy.abs(numpy.linalg.det(sides)) > 1e-12
    triangles, start, sides = triangles[whole], start[whole], sides[whole]
    shares = numpy.einsum("tij,ptj->pti", numpy.linalg.inv(sides), places[:, None] - start)
    shares = numpy.concatenate((1 - shares.sum(axis=2, keepdims=True), shares), axis=2)
    chosen = shares.min(axis=2).argmax(axis=1)
    shares = numpy.maximum(shares[numpy.arange(len(places)), chosen], 0)
    shares /= shares.sum(axis=1, keepdims=True)
    return (points[triangles[chosen]] * shares[:, :, None]).sum(axis=1)


def _imbalance(way: Filling, lengths: tuple[int, ...], outline: numpy.ndarray) -> float:
    # How far the quads of a filling are from being alike on the flat patch.
    if way.cut is None:
        return 0.0
    ends = [
        sum(lengths[:side]) + place
        for side, place in zip(way.cut.sides, way.cut.places, strict=True)
    ]
    reach = numpy.linalg.norm(outline[ends[0]] - outline[ends[1] % len(outline)])
    edge = numpy.linalg.norm(numpy.roll(outline, -1, axis=0) - outline, axis=1).mean()
    spokes = [spoke for part in way.cut.parts for spoke in part]
    uneven = numpy.std(spokes) / numpy.mean(spokes)
    return abs(numpy.log(way.cut.length * edge / max(reach, 1e-9))) + 0.3 * uneven
