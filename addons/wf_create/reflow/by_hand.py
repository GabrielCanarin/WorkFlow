# What the user drew and painted, where the path works the shape: in its seat, on both sides of a
# mirror, and moved with the loose pieces it lies on.
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

import numpy

from ..core.mirror import Plane, nearly_alike
from ..runtime.heat import Strokes
from ..runtime.path_run import PathTask
from ..runtime.retopology import Drawing
from ..services.polylines import Line, point_tree, reflected, resampled, samples
from ..services.step_files import Saved, lines_of, loaded, paint_on
from ..services.surface_drawn import on_both_sides, one_side, stretches
from ..services.surface_heat import facing_of
from ..services.surface_topology import Surface, triangle_tree
from ..services.symmetry import turned
from .measure import quad_side
from .pieces import Pieces
from .seat import Seat

# So many places are enough to read smooth paint from.
_READ = 200_000
# In quads: how closely a line is looked at, how far its other half may be from where it is
# reflected, the room round one without another half, and how far a line is from its piece. Then how
# far the edge of a stroke may be from where it is reflected.
_STEP, _SAME_PLACE, _ROOM, _ON_PIECE, _EDGE = 0.25, 1.0, 5.0, 1.0, 1.5
# How much the paint of both sides may differ, from 0 to 1.
_AS_HOT = 0.25


@dataclass(frozen=True)
class ByHand:
    lines: list[Line] = field(default_factory=list)
    # With places of their own.
    strokes: Strokes | None = None

    @classmethod
    def of(cls, task: PathTask) -> Self:
        strokes, drawing = task.strokes, task.drawing
        if not task.detail:
            # Every quad is as large as the others then, whatever was painted.
            strokes = None
        elif strokes is not None and strokes.places is None:
            strokes = Strokes(strokes.facing, strokes.paint, task.points)
        return cls([] if drawing is None else lines_of(drawing.named(), "line"), strokes)

    def __bool__(self) -> bool:
        return bool(self.lines) or self.strokes is not None

    @property
    def drawing(self) -> Drawing | None:
        # The lines as the tasks of the path and of the engine take them.
        return Drawing.of([(line.points, line.closed) for line in self.lines])

    def seated(self, seat: Seat, planes: Sequence[Plane]) -> Self:
        # planes: where they are in that seat. The lines are on both sides of them, and so is the
        # paint of the kept one.
        lines, strokes = self.lines, self.strokes
        lines = [Line(seat.placed(line.points), line.closed) for line in lines]
        for plane in planes:
            lines = on_both_sides(lines, plane)
        if strokes is not None:
            facing, places = seat.turned(strokes.facing), seat.placed(strokes.places)
            strokes = _on_both_sides(Strokes(facing, strokes.paint, places), planes)
        return type(self)(lines, strokes)

    def one_side(self, planes: Sequence[Plane]) -> Self:
        # For the engine alone, which reflects what it is given.
        lines = self.lines
        for plane in planes:
            lines = one_side(lines, plane)
        return type(self)(lines, self.strokes)

    def by_piece(self, pieces: Pieces) -> list[tuple[int, Line]]:
        # Each stretch of the lines and the piece it lies on.
        if not self.lines:
            return []
        walls, found = triangle_tree(*pieces.mesh), []
        for line in self.lines:
            even = resampled(line, _STEP * pieces.quad)
            _, _, triangle, away = walls.nearest(even.points)
            piece = numpy.where(away < _ON_PIECE * pieces.quad, pieces.piece[triangle], -1)
            for number in numpy.unique(piece[piece >= 0]).tolist():
                found += [(number, part) for part in stretches(even, piece == number)]
        return found

    def on_pieces(self, pieces: Pieces) -> Self:
        # As the pieces are laid out beside each other.
        lines = [
            Line(pieces.moved(part.points, piece), part.closed)
            for piece, part in self.by_piece(pieces)
        ]
        strokes = None if self.strokes is None else _paint_on_pieces(self.strokes, pieces)
        return type(self)(lines, strokes)

    def told_apart(self, twin: Path, clean: Path, count: int) -> float:
        # Writes over the file that says how alike the sides are: what was asked for on one side
        # only is there on that side only. The share of the surface that differs then, or 0 when
        # the file stays as it was.
        found, shape = loaded(str(twin)), loaded(str(clean))
        if not found["alike"]:
            return 0.0
        turn, plane = float(found["turn"]), Plane(0, float(found["place"]))
        surface = Surface.of(turned(shape["points"], turn), shape["triangles"])
        quad = quad_side(surface.points, surface.triangles, count)
        alone = self._turned(turn)._alone(surface, plane, quad)
        if not alone.any():
            return 0.0
        told = _told(alone, surface, plane, quad) | {"alike": numpy.array(True)}
        told["apart"] = told["apart"] | found["apart"]
        unlike = told["apart"] | told.get("alone", False)
        share = float(surface.areas @ unlike[surface.triangles].any(axis=1) / surface.areas.sum())
        if not nearly_alike(1.0, share):
            told = {"alike": numpy.array(False), "apart": numpy.zeros_like(unlike)}
        numpy.savez(twin, **found | told)
        return share

    def _turned(self, degrees: float) -> Self:
        lines, strokes = self.lines, self.strokes
        lines = [Line(turned(line.points, degrees), line.closed) for line in lines]
        if strokes is not None:
            facing, places = (turned(each, degrees) for each in (strokes.facing, strokes.places))
            strokes = Strokes(facing, strokes.paint, places)
        return type(self)(lines, strokes)

    def _alone(self, surface: Surface, plane: Plane, quad: float) -> numpy.ndarray:
        # Which points something was asked for that was not asked for across the plane.
        alone = _drawn_alone(self.lines, surface.points, plane, quad)
        if self.strokes is not None:
            alone |= _painted_alone(self.strokes, surface, plane, quad)
        return alone


def _told(alone: numpy.ndarray, surface: Surface, plane: Plane, quad: float) -> Saved:
    # What the file of the two sides says then. When all of it is on one side the other one is made
    # as if nothing was asked for, and it is never the one that changes.
    places = surface.points[alone]
    sides = numpy.sign(places[:, plane.axis] - plane.place)
    if len(numpy.unique(sides)) == 1:
        nothing = numpy.zeros_like(alone)
        return {"apart": nothing, "alone": alone, "side": numpy.array(-int(sides[0]))}
    across = point_tree(reflected(places, plane)).nearest(surface.points)[1] < quad
    return {"apart": alone | across}


def _on_both_sides(strokes: Strokes, planes: Sequence[Plane]) -> Strokes:
    facing, paint, places = strokes.facing, strokes.paint, strokes.places
    kept = numpy.isfinite(places).all(axis=1)
    for plane in planes:
        kept &= plane.side * (places[:, plane.axis] - plane.place) >= 0
    facing, paint, places = facing[kept], paint[kept], places[kept]
    for plane in planes:
        ways = facing.copy()
        ways[:, plane.axis] *= -1
        facing, paint = numpy.concatenate((facing, ways)), numpy.concatenate((paint, paint))
        places = numpy.concatenate((places, reflected(places, plane)))
    return Strokes(facing, paint, places)


def _paint_on_pieces(strokes: Strokes, pieces: Pieces) -> Strokes:
    points, triangles = pieces.mesh
    facing = facing_of(Surface.of(points, triangles))
    piece, point = pieces.own_points
    step = len(point) // _READ + 1
    piece, point = piece[::step], point[::step]
    paint = paint_on(strokes.named(), points[point], facing[point])
    return Strokes(facing[point], paint, pieces.moved(points[point], piece))


def _drawn_alone(
    lines: Sequence[Line], points: numpy.ndarray, plane: Plane, quad: float
) -> numpy.ndarray:
    places, _ = samples(lines, _STEP * quad)
    if len(places):
        there = point_tree(places).nearest(reflected(places, plane))[1]
        places = places[there > _SAME_PLACE * quad]
    if not len(places):
        return numpy.zeros(len(points), dtype=bool)
    return point_tree(places).nearest(points)[1] < _ROOM * quad


def _painted_alone(strokes: Strokes, surface: Surface, plane: Plane, quad: float) -> numpy.ndarray:
    facing = facing_of(surface)
    here = paint_on(strokes.named(), surface.points, facing)
    facing[:, plane.axis] *= -1
    there = paint_on(strokes.named(), reflected(surface.points, plane), facing)
    alone = (here - there).max(axis=1) > _AS_HOT
    # A thin edge is only a stroke whose other half is not quite where it is reflected.
    edge = point_tree(surface.points[~alone]).nearest(surface.points)[1] < _EDGE * quad
    core = surface.points[alone & ~edge]
    if not len(core):
        return numpy.zeros_like(alone)
    return alone & (point_tree(core).nearest(surface.points)[1] < 2 * _EDGE * quad)
