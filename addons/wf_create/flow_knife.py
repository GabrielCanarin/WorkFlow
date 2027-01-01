# The knife of the flow over the mesh on screen: a stroke from side to side goes right through the
# mesh, and one that comes back to its start cuts out what is inside it.
import bpy
import numpy

from .core.heat import places_between
from .core.pen import SHORTEST, STRING, FlowTool, Place, pulled
from .flow_pen import Pen, Sight, Tool, show
from .services.flow_cuts import add_cuts, cut_through
from .services.knife import Stroke, View

# In pixels: how far apart the places of the stroke are, and how close to a place the stroke passes
# over the cut it leaves there.
_STEP, _PASSES = 3.0, 10.0
# A knife is put down farther beside the mesh than a pen.
_ROUNDS = 4


def tool_in_hand(context: bpy.types.Context) -> Tool:
    cuts = context.window_manager.wf_create.flow_tool == FlowTool.CUT.name
    return Knife(context) if cuts else Pen(context)


class Knife(Tool):
    KIND = FlowTool.CUT

    def __init__(self, context: bpy.types.Context) -> None:
        super().__init__(context)
        self._stroke: list[Place] = []

    def start(self, context: bpy.types.Context, mouse: Place) -> bool:
        if self._spot_beside(context, mouse, _ROUNDS) is None:
            return False
        self._start = self._pen = mouse
        self._stroke = [mouse]
        self._look(mouse)
        return True

    def draw(self, _context: bpy.types.Context, mouse: Place) -> None:
        self._follow(pulled(self._pen, mouse, STRING * self._scale))
        self._look(mouse)

    def finish(self, context: bpy.types.Context, mouse: Place) -> bool:
        # Whether it went through the mesh.
        closed = self._closing()
        if not closed:
            self._follow(mouse)
        spots = [self._spot(context, place, _PASSES) for place in self._stroke]
        spots = [spot for spot in spots if spot is not None]
        if not spots or self._travelled < SHORTEST * self._scale:
            return False
        to_scene = self._shown.matrix_world.copy()
        seen = numpy.array([to_scene @ spot.place for spot in spots])
        region, eye = context.region, context.region_data
        cuts = cut_through(
            self._mesh_of_source(context),
            to_scene,
            View(numpy.array(eye.perspective_matrix), (region.width, region.height)),
            Stroke(self._stroke, closed, seen, max(spot.reach for spot in spots)),
        )
        # Only now: it changes the original, which frees the mesh that is read.
        start = numpy.array(spots[0].place)
        add_cuts(self._source, cuts, start, around=closed, mirrored=self._mirrored)
        return bool(cuts)

    def _mesh_of_source(self, context: bpy.types.Context) -> bpy.types.Object:
        return self._source.evaluated_get(context.evaluated_depsgraph_get())

    def _follow(self, wanted: Place) -> None:
        places = places_between(self._pen, wanted, _STEP * self._scale)
        if places:
            self._stroke += places
            self._travelled += len(places) * _STEP * self._scale
            self._pen = places[-1]

    def _look(self, mouse: Place) -> None:
        show(Sight(self._pen, mouse, stroke=tuple(self._stroke), closing=self._closing()))
