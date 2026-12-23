# The eraser of the Settings over the creases on screen: which one is under the mouse and what a
# click does to it. The operators move it and the view draws it.
import bpy
import numpy

from . import crease_reader
from .core.pen import Place
from .selection import selected_source, shown_mesh
from .services.brush_aim import spot_under
from .services.flow_lines import Reach, line_near
from .services.heat_stroke import can_be_painted
from .services.polylines import Line

# In pixels: how close the mouse is to a line to be on it.
_PICK = 14.0


class _Aimed:
    number: int | None = None


_aimed = _Aimed()


def aimed() -> int | None:
    return _aimed.number


def put_away() -> None:
    _aimed.number = None


def aim(context: bpy.types.Context, mouse: Place) -> bool:
    # Whether it is over another line than before.
    before, _aimed.number = _aimed.number, _under(context, mouse)
    return _aimed.number != before


def click(context: bpy.types.Context, mouse: Place) -> bool:
    number = _under(context, mouse)
    if number is None:
        return False
    source = selected_source(context)
    if not can_be_painted(source):
        raise ValueError("This mesh belongs to another file and its creases cannot be erased.")
    crease_reader.toggle(source, context.evaluated_depsgraph_get(), number)
    return True


def _under(context: bpy.types.Context, mouse: Place) -> int | None:
    depsgraph, target = context.evaluated_depsgraph_get(), shown_mesh(context)
    creases = crease_reader.creases(selected_source(context), depsgraph)
    if not creases or not target.matrix_world.determinant():
        return None
    pixels = _PICK * context.preferences.system.ui_scale
    eye = context.region, context.region_data
    spot = spot_under(target.evaluated_get(depsgraph), eye, mouse, pixels)
    if spot is None:
        return None
    reach = Reach(spot.reach, numpy.array(target.matrix_world.to_3x3()))
    lines = [(crease.number, Line(crease.points)) for crease in creases]
    return line_near(lines, spot.place, reach)
