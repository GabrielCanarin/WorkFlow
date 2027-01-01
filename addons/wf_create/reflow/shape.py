# The shape that the quads are laid on: its clean surface, what was found on it, and the lines that
# the rows follow.
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import Self

import numpy

from ..core.mirror import Plane
from ..services.polylines import Line, point_tree
from ..services.step_files import lines_of, loaded
from .native import NearestPlaces
from .quad_mesh import QuadMesh, median_edge
from .rows.hems import Hems
from .rows.walls import ShapeWalls
from .sizes import Sizes

# In degrees: the steps know no plane that is turned more than this.
_UPRIGHT = 1.0
# In quads: lines that go no farther over the mirror than this are drawn on one side only.
_ON_ONE_SIDE = 0.02
# The sides are worked together when more than this share of the vertices has another one across
# the mirror that is no farther from its place than this, in quads.
_LAID_ALIKE, _ACROSS = 0.5, 0.3


@dataclass(frozen=True)
class Surface:
    # `points` with the small relief of the shape, `clean` without it, `calm` as the corners were
    # looked for on it.
    points: numpy.ndarray
    triangles: numpy.ndarray
    clean: numpy.ndarray
    calm: numpy.ndarray
    corners: list[Line]
    # The plane between two sides that are alike, and which points have no equal beyond it.
    mirror: Plane | None
    unlike: numpy.ndarray

    @classmethod
    def read(cls, folder: Path) -> Self:
        # From the files of `runtime/shape_run.py`.
        corners, clean = loaded(str(folder / "corners.npz")), loaded(str(folder / "clean.npz"))
        twin = loaded(str(folder / "twin.npz"))
        upright = bool(twin["alike"]) and abs(float(twin["turn"])) < _UPRIGHT
        unlike = twin["apart"] | twin.get("alone", False)
        return cls(
            corners["detailed"].astype(numpy.float64),
            corners["triangles"].astype(numpy.int64),
            clean["points"].astype(numpy.float64),
            corners["points"].astype(numpy.float64),
            lines_of(corners, "corner"),
            Plane(0, float(twin["place"])) if upright else None,
            unlike if upright else numpy.zeros(len(clean["points"]), dtype=bool),
        )


@dataclass(frozen=True)
class Shape:
    points: numpy.ndarray
    triangles: numpy.ndarray
    # The length of a quad of the mesh that is laid on it.
    quad: float
    # The lines the rows follow, on both sides. Some shapes have none.
    guides: list[Line]
    # The x of the plane between two alike sides, and the places without an equal beyond it.
    mirror: float | None = None
    unlike: numpy.ndarray | None = None
    # What the user painted on it, and the circles they drew that no row has room to go round.
    sizes: Sizes | None = None
    circles: list[Line] = field(default_factory=list)

    @classmethod
    def of(cls, surface: Surface, guides: Sequence[Line], mesh: QuadMesh) -> Self:
        quad = median_edge(mesh)
        mirror = None if surface.mirror is None else surface.mirror.place
        unlike = surface.clean[surface.unlike] if surface.unlike.any() else None
        shape = cls(surface.points, surface.triangles, quad, list(guides), mirror, unlike)
        return replace(shape, guides=shape.guides + shape._other_side())

    @cached_property
    def size(self) -> float:
        return float(numpy.ptp(self.points, axis=0).max())

    @cached_property
    def middles(self) -> numpy.ndarray:
        # Of the triangles.
        return self.points[self.triangles].mean(axis=1)

    @cached_property
    def nearest(self) -> NearestPlaces:
        return NearestPlaces(self.points, self.triangles)

    @cached_property
    def hems(self) -> Hems:
        return Hems.of(self.points, self.triangles, self.quad)

    @cached_property
    def walls(self) -> ShapeWalls:
        return ShapeWalls(self.nearest)

    def mirrored(self, points: numpy.ndarray) -> numpy.ndarray:
        return points * [-1, 1, 1] + [2 * (self.mirror or 0), 0, 0]

    def replaced(self, points: numpy.ndarray, triangles: numpy.ndarray) -> Self:
        return replace(self, points=points, triangles=triangles)

    def as_laid(self, mesh: QuadMesh) -> Self:
        # Alike sides whose quads do not lie alike have no pairs to work on together: then each
        # side is worked alone.
        if self.mirror is None:
            return self
        used = mesh.points[numpy.unique(mesh.quads)]
        away = point_tree(used).nearest(self.mirrored(used))[1]
        if (away < _ACROSS * self.quad).mean() >= _LAID_ALIKE:
            return self
        return replace(self, mirror=None, unlike=None)

    def _other_side(self) -> list[Line]:
        # What the lines leave out when they are drawn on one side of the mirror only.
        if self.mirror is None or not self.guides:
            return []
        across = [line.points[:, 0] - self.mirror for line in self.guides]
        off = _ON_ONE_SIDE * self.quad
        if min(each.min() for each in across) <= -off and max(each.max() for each in across) >= off:
            return []
        return [
            Line(self.mirrored(line.points), line.closed)
            for line, each in zip(self.guides, across, strict=True)
            if numpy.abs(each).max() > off
        ]
