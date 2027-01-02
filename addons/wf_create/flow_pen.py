# The pen of the flow over the mesh on screen: what it is drawing or about to erase. The operators
# move it and the view draws it.
from dataclasses import dataclass
from itertools import product

import bpy
import numpy

from .core.heat import places_between
from .core.pen import SHORTEST, STRING, FlowTool, Place, closes, pulled
from .flow_on_screen import lines_on_screen
from .on_screen import TOOL_MIRRORS
from .selection import selected_source, shown_mesh
from .services.brush_aim import Spot, spot_under
from .services.flow_lines import Reach, add_line, calmed, cut_at, mirrors_on
from .services.heat_stroke import can_be_painted
from .services.shown_lines import ShownLine, landing, lines_near, reflections, remove_lines

# In pixels: how often the pen reads the mesh and how close the mouse is to a line to erase it.
_STEP, _PICK = 3.0, 14.0
# A line that starts or ends this close to another, or to a mirror, meets it there.
_JOIN = 24.0
# A line may start this far beside the mesh.
_BESIDE = 40.0
# A step this many times longer than the last ones left one part of the mesh for another.
_LEAP = 12.0


@dataclass(frozen=True)
class Sight:
    pen: Place
    # Where the string to it is held, only while it draws.
    mouse: Place | None = None
    erasing: bool = False
    # Of the lines shown, the ones that would be erased.
    chosen: frozenset[int] = frozenset()
    # What was drawn so far, in the space of the mesh, its reflections, and whether it would close
    # now.
    drawn: tuple[numpy.ndarray, ...] = ()
    reflected: tuple[numpy.ndarray, ...] = ()
    closing: bool = False
    # Where the line would start or end on another one, or on a mirror.
    landing: numpy.ndarray | None = None
    # The stroke of a knife, in pixels: it also goes beside the mesh.
    stroke: tuple[Place, ...] = ()


class _Seen:
    sight: Sight | None = None


_seen = _Seen()


def sight() -> Sight | None:
    return _seen.sight


def show(sight: Sight) -> None:
    _seen.sight = sight


def put_away() -> None:
    _seen.sight = None


class Tool:
    # What draws lines over the mesh on screen and erases its own.
    KIND: FlowTool

    def __init__(self, context: bpy.types.Context) -> None:
        self._source = selected_source(context)
        if not can_be_painted(self._source):
            raise ValueError("This mesh belongs to another file and cannot be drawn on.")
        self._shown = target = shown_mesh(context)
        self._scale = context.preferences.system.ui_scale
        self._mirrored = getattr(context.window_manager.wf_create, TOOL_MIRRORS[self.KIND])
        if not target.matrix_world.determinant():
            raise ValueError("The scale of this mesh is 0, so it cannot be drawn on.")
        # Both meshes share one space, also when the quads were moved away from the original.
        self._to_scene = numpy.array(target.matrix_world.to_3x3())
        self._start: Place | None = None
        self._pen: Place = (0.0, 0.0)
        self._travelled = 0.0

    def aim(self, context: bpy.types.Context, mouse: Place, erasing: bool) -> None:
        chosen = self._lines_under(context, mouse) if erasing else frozenset()
        show(Sight(mouse, erasing=erasing, chosen=chosen))

    def erase(self, context: bpy.types.Context, mouse: Place) -> bool:
        chosen = self._lines_under(context, mouse)
        if chosen:
            remove_lines(self._source, self._lines(context), chosen)
        self.aim(context, mouse, erasing=True)
        return bool(chosen)

    def _mesh(self, context: bpy.types.Context) -> bpy.types.Object:
        # Read again each time: a change to the original frees the evaluated one.
        return self._shown.evaluated_get(context.evaluated_depsgraph_get())

    def _closing(self) -> bool:
        return closes(self._start, self._pen, self._travelled, self._scale)

    def _lines_under(self, context: bpy.types.Context, mouse: Place) -> frozenset[int]:
        spot = self._spot(context, mouse, _PICK)
        if spot is None:
            return frozenset()
        reach = self._reach_of(spot)
        lines, cuts = self._lines(context), self.KIND is FlowTool.CUT
        own = [index for index, line in enumerate(lines) if line.cut is cuts]
        near = lines_near(
            [lines[index] for index in own], spot.place, reach, mirrored=self._mirrored
        )
        return frozenset(own[index] for index in near)

    def _lines(self, context: bpy.types.Context) -> tuple[ShownLine, ...]:
        return lines_on_screen(self._source, self._mesh(context))

    def _spot(self, context: bpy.types.Context, place: Place, pixels: float) -> Spot | None:
        eye = context.region, context.region_data
        return spot_under(self._mesh(context), eye, place, pixels * self._scale)

    def _spot_beside(
        self, context: bpy.types.Context, place: Place, rounds: int = 1
    ) -> Spot | None:
        # A line across an arm starts just beside it.
        for step in range(1, rounds + 1):
            away = step * _BESIDE * self._scale
            for across, up in product((-away, 0, away), repeat=2):
                spot = self._spot(context, (place[0] + across, place[1] + up), _JOIN)
                if spot is not None:
                    return spot
        return None

    def _reach_of(self, spot: Spot) -> Reach:
        return Reach(spot.reach, self._to_scene)


class Pen(Tool):
    KIND = FlowTool.DRAW

    def __init__(self, context: bpy.types.Context) -> None:
        super().__init__(context)
        self._reach = Reach(0.0, self._to_scene)
        # A new piece starts where the pen leaves the mesh or leaps to another part of it.
        self._pieces: list[list[tuple[float, float, float]]] = []

    def aim(self, context: bpy.types.Context, mouse: Place, erasing: bool) -> None:
        super().aim(context, mouse, erasing)
        if not erasing:
            show(Sight(mouse, landing=self._landing(context, mouse)))

    def start(self, context: bpy.types.Context, mouse: Place) -> bool:
        self._start = self._pen = mouse
        spot = self._spot(context, mouse, _JOIN)
        near = spot or self._spot_beside(context, mouse)
        if near is None:
            return False
        self._reach = self._reach_of(near)
        self._pieces = [[spot.place[:]] if spot else []]
        landed = self._landing(context, mouse)
        if landed is not None:
            self._pieces = [[tuple(landed.tolist())]]
        self._look(context, mouse)
        return True

    def draw(self, context: bpy.types.Context, mouse: Place) -> None:
        wanted = pulled(self._pen, mouse, STRING * self._scale)
        self._follow(context, wanted)
        self._look(context, mouse)

    def finish(self, context: bpy.types.Context, mouse: Place) -> bool:
        # Whether there was enough of a line to keep. One that stays open goes up to the mouse.
        if not self._closing():
            self._follow(context, mouse)
        whole = self._closing()
        landed = self._end(context, mouse)
        seen, lines = self._mesh(context), []
        for points in self._drawn(landed):
            if len(points) * _STEP < SHORTEST:
                continue
            length = float(numpy.linalg.norm(numpy.diff(points, axis=0), axis=1).sum())
            spacing = 2 * length / len(points)
            if spacing:
                lines.append(calmed(points, whole, spacing, seen))
        # Only now: the first one kept changes the original, which frees the mesh that is read.
        for line in lines:
            add_line(self._source, line, self._reach, mirrored=self._mirrored)
        return bool(lines)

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
        here, piece = spot.place[:], self._pieces[-1]
        reach = self._reach_of(spot)
        if piece and reach.away(numpy.subtract(here, piece[-1])) > _LEAP * reach.distance:
            piece = []
            self._pieces.append(piece)
        piece.append(here)

    def _look(self, context: bpy.types.Context, mouse: Place) -> None:
        landed = self._end(context, mouse)
        drawn = tuple(piece for piece in self._drawn(landed) if len(piece) > 1)
        show(
            Sight(
                self._pen,
                mouse,
                drawn=drawn,
                reflected=self._reflected(context, drawn) if self._mirrored else (),
                closing=self._closing(),
                landing=landed,
            )
        )

    def _reflected(
        self, context: bpy.types.Context, drawn: tuple[numpy.ndarray, ...]
    ) -> tuple[numpy.ndarray, ...]:
        seen = self._mesh(context)
        return tuple(copy for piece in drawn for copy in reflections(self._source, piece, seen))

    def _drawn(self, landed: numpy.ndarray | None) -> list[numpy.ndarray]:
        pieces = [numpy.array(piece) for piece in self._pieces if piece]
        if landed is not None and pieces:
            pieces[-1] = cut_at(pieces[-1], landed, self._reach)
        return pieces

    def _end(self, context: bpy.types.Context, mouse: Place) -> numpy.ndarray | None:
        # Not before the line has left the one it may have started on.
        if self._closing() or self._travelled < 2 * _JOIN * self._scale:
            return None
        return self._landing(context, mouse)

    def _landing(self, context: bpy.types.Context, mouse: Place) -> numpy.ndarray | None:
        spot = self._spot(context, mouse, _JOIN)
        if spot is None:
            return None
        mirrors = mirrors_on(self._source) if self._mirrored else ()
        # A line goes over a cut: each part follows its own stretch.
        lines = [line for line in self._lines(context) if not line.cut]
        return landing(lines, mirrors, spot.place, self._reach_of(spot))

    def _closing(self) -> bool:
        # Not over a gap, which would leave the ring open.
        return len(self._pieces) == 1 and super()._closing()
