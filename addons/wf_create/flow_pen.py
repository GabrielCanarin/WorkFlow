# The pen of the flow over the mesh on screen: what it is drawing or about to erase. The operators
# move it and the view draws it.
from dataclasses import dataclass
from itertools import product

import bpy
import numpy

from .core.heat import places_between
from .core.pen import SHORTEST, STRING, Place, closes, pulled
from .selection import selected_source, shown_mesh
from .services.brush_aim import Spot, spot_under
from .services.flow_lines import add_line, calmed, line_near, remove_line
from .services.heat_stroke import can_be_painted

# In pixels: how often the pen reads the mesh and how close the mouse is to a line to erase it.
_STEP, _PICK = 3.0, 14.0
# The ends of two lines this close become one line.
_JOIN = 24.0
# A line may start this far beside the mesh.
_BESIDE = 40.0
# A step this many times longer than the last ones left one part of the mesh for another.
_LEAP = 12.0


@dataclass(frozen=True)
class Sight:
    pen: Place
    # The string to the mouse, only while it draws.
    mouse: Place | None = None
    erasing: bool = False
    # The line that would be erased.
    chosen: int | None = None
    # What was drawn so far, in the space of the original, and whether it would close now.
    drawn: tuple[numpy.ndarray, ...] = ()
    closing: bool = False


class _Seen:
    sight: Sight | None = None


_seen = _Seen()


def sight() -> Sight | None:
    return _seen.sight


def put_away() -> None:
    _seen.sight = None


class Pen:
    def __init__(self, context: bpy.types.Context) -> None:
        self._source = selected_source(context)
        if not can_be_painted(self._source):
            raise ValueError("This mesh belongs to another file and cannot be drawn on.")
        self._shown = target = shown_mesh(context)
        self._scale = context.preferences.system.ui_scale
        self._to_source = self._source.matrix_world.inverted() @ target.matrix_world
        self._size = self._source.matrix_world.to_scale()
        self._start: Place | None = None
        self._pen: Place = (0.0, 0.0)
        self._travelled = 0.0
        self._reach = 0.0
        # A new piece starts where the pen leaves the mesh or leaps to another part of it.
        self._pieces: list[list[tuple[float, float, float]]] = []

    def aim(self, context: bpy.types.Context, mouse: Place, erasing: bool) -> None:
        chosen = self._line_under(context, mouse) if erasing else None
        _seen.sight = Sight(mouse, erasing=erasing, chosen=chosen)

    def erase(self, context: bpy.types.Context, mouse: Place) -> bool:
        number = self._line_under(context, mouse)
        if number is not None:
            remove_line(self._source, number)
        self.aim(context, mouse, erasing=True)
        return number is not None

    def start(self, context: bpy.types.Context, mouse: Place) -> bool:
        self._start = self._pen = mouse
        spot = self._spot(context, mouse, _JOIN)
        near = spot or self._spot_beside(context, mouse)
        if near is None:
            return False
        self._reach = self._length(near.reach)
        self._pieces = [[self._placed(spot)] if spot else []]
        self._look(mouse)
        return True

    def draw(self, context: bpy.types.Context, mouse: Place) -> None:
        wanted = pulled(self._pen, mouse, STRING * self._scale)
        self._follow(context, wanted)
        self._look(mouse)

    def finish(self, context: bpy.types.Context, mouse: Place) -> bool:
        # Whether there was enough of a line to keep. One that stays open goes up to the mouse.
        if not self._closing():
            self._follow(context, mouse)
        whole = self._closing() and len(self._pieces) == 1
        seen, lines = self._mesh(context), []
        for piece in self._pieces:
            points = numpy.array(piece)
            if len(points) * _STEP < SHORTEST:
                continue
            length = float(numpy.linalg.norm(numpy.diff(points, axis=0), axis=1).sum())
            spacing = 2 * length / len(points)
            if spacing:
                lines.append(calmed(points, whole, spacing, seen))
        # Only now: the first one kept changes the original, which frees the mesh that is read.
        for line in lines:
            add_line(self._source, line, self._reach)
        return bool(lines)

    def _mesh(self, context: bpy.types.Context) -> bpy.types.Object:
        # Read again each time: a change to the original frees the evaluated one.
        return self._shown.evaluated_get(context.evaluated_depsgraph_get())

    def _follow(self, context: bpy.types.Context, wanted: Place) -> None:
        for place in places_between(self._pen, wanted, _STEP * self._scale):
            self._add(context, place)
            self._travelled += _STEP * self._scale
            self._pen = place

    def _add(self, context: bpy.types.Context, place: Place) -> None:
        spot = self._spot(context, place, _STEP)
        if spot is None:
            if self._pieces[-1]:
                self._pieces.append([])
            return
        here, piece = self._placed(spot), self._pieces[-1]
        if piece and numpy.linalg.norm(numpy.subtract(here, piece[-1])) > _LEAP * self._length(
            spot.reach
        ):
            piece = []
            self._pieces.append(piece)
        piece.append(here)

    def _look(self, mouse: Place) -> None:
        drawn = tuple(numpy.array(piece) for piece in self._pieces if len(piece) > 1)
        _seen.sight = Sight(self._pen, mouse, drawn=drawn, closing=self._closing())

    def _closing(self) -> bool:
        return closes(self._start, self._pen, self._travelled, self._scale)

    def _line_under(self, context: bpy.types.Context, mouse: Place) -> int | None:
        spot = self._spot(context, mouse, _PICK)
        if spot is None:
            return None
        return line_near(self._source, self._placed(spot), self._length(spot.reach))

    def _spot(self, context: bpy.types.Context, place: Place, pixels: float) -> Spot | None:
        eye = context.region, context.region_data
        return spot_under(self._mesh(context), eye, place, pixels * self._scale)

    def _spot_beside(self, context: bpy.types.Context, place: Place) -> Spot | None:
        # A line across an arm starts just beside it.
        away = _BESIDE * self._scale
        for across, up in product((-away, 0, away), repeat=2):
            spot = self._spot(context, (place[0] + across, place[1] + up), _JOIN)
            if spot is not None:
                return spot
        return None

    def _placed(self, spot: Spot) -> tuple[float, float, float]:
        return (self._to_source @ spot.place)[:]

    def _length(self, in_scene: float) -> float:
        # In the space of the original, where the lines are saved.
        return in_scene / (max(map(abs, self._size)) or 1.0)
