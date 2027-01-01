# The lines drawn over the model for the edges to follow and the cuts that divide it, their
# reflections fainter, and the pen or the knife with the line it is making.
import bpy
import gpu
import numpy
from mathutils import Vector

from .. import flow_on_screen, flow_pen
from ..core.heat import Brush
from ..core.pen import FlowTool
from ..flow_on_screen import lines_on_screen
from ..on_screen import flow_tool_in_hand, lines_are_wanted
from ..selection import selected_source, shown_mesh
from .brush_cursor import draw_badge
from .strokes import Guides, circle, fill, nearer, stroke

_LINE, _CUT, _NEW = (0.30, 1.0, 0.62), (1.0, 0.76, 0.20), (1.0, 1.0, 1.0)
_ERASED, _DARK = (1.0, 0.30, 0.26), (0.0, 0.0, 0.0)
_REFLECTED = 0.5
# In pixels.
_PEN, _DOT, _WIDTH = 3.5, 6.0, 2.5
_handles: list[object] = []
_guides = Guides()


def draw_lines() -> None:
    context = bpy.context
    if context.mode != "OBJECT" or not lines_are_wanted(context):
        return
    try:
        source = selected_source(context)
    except ValueError:
        return
    shown = shown_mesh(context)
    lines = lines_on_screen(source, shown.evaluated_get(context.evaluated_depsgraph_get()))
    drawn = len(source.wf_create_retopology.lines)
    sight = None if flow_tool_in_hand(context) is FlowTool.NONE else flow_pen.sight()
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("LESS_EQUAL")
    # The dark edge would hide parts of the line it belongs to.
    gpu.state.depth_mask_set(False)
    scale = context.preferences.system.ui_scale
    with gpu.matrix.push_pop():
        gpu.matrix.load_matrix(nearer(scale) @ gpu.matrix.get_model_view_matrix())
        gpu.matrix.multiply_matrix(shown.matrix_world)
        chosen = frozenset() if sight is None else sight.chosen
        numbered = list(enumerate(lines))
        # The reflections come last in the list and first on the screen, under the drawn ones. A cut
        # that goes over the mirror looks as whole as it is.
        faint = [pair for pair in numbered[drawn:] if not pair[1].joined]
        strong = [pair for pair in numbered if pair[0] < drawn or pair[1].joined]
        for part, strength in ((faint, _REFLECTED), (strong, 1.0)):
            kept = [line for index, line in part if index not in chosen]
            for cut, color in ((False, _LINE), (True, _CUT)):
                drawn_so = [line.points for line in kept if line.cut is cut]
                _guides.draw(drawn_so, color, strength, scale)
        aimed = [line.points for index, line in numbered if index in chosen]
        _guides.draw(aimed, _ERASED, 1.0, scale)
        if sight is not None:
            color = _LINE if sight.closing else _NEW
            _guides.draw(sight.reflected, color, _REFLECTED, scale)
            _guides.draw(sight.drawn, color, 1.0, scale)
            if sight.landing is not None:
                _dot(sight.landing, scale)
    gpu.state.depth_mask_set(True)
    gpu.state.depth_test_set("NONE")
    gpu.state.blend_set("NONE")


def draw_pen(mouse: tuple[int, int]) -> None:
    context = bpy.context
    if flow_tool_in_hand(context) is FlowTool.NONE:
        flow_pen.put_away()
        return
    sight = flow_pen.sight()
    if sight is None:
        return
    scale = context.preferences.system.ui_scale
    gpu.state.blend_set("ALPHA")
    if sight.erasing:
        draw_badge(mouse, scale, Brush.PAINT, fewer=True)
    elif sight.mouse is not None:
        # The callback gets the mouse in the window and the pen is in the view.
        pen = tuple(
            here + there - other
            for here, there, other in zip(mouse, sight.pen, sight.mouse, strict=True)
        )
        if len(sight.stroke) > 1:
            to_window = [mouse[axis] - sight.mouse[axis] for axis in range(2)]
            path = [(x + to_window[0], y + to_window[1]) for x, y in sight.stroke]
            stroke(path, _WIDTH * scale, (*(_CUT if sight.closing else _NEW), 1.0))
        stroke([pen, mouse], scale, (*_NEW, 0.5))
        stroke(circle(pen, _PEN * scale), 1.5 * scale, (*_NEW, 1.0))
    else:
        stroke(circle(mouse, _PEN * scale), 1.5 * scale, (*_NEW, 1.0))
    gpu.state.blend_set("NONE")


def _dot(place: numpy.ndarray, scale: float) -> None:
    # A round one, always facing the eye.
    middle = gpu.matrix.get_model_view_matrix() @ Vector(place)
    projection = gpu.matrix.get_projection_matrix()
    pixel = 2 / (projection[0][0] * gpu.state.viewport_get()[2])
    if not projection[3][3]:
        pixel *= -middle.z
    with gpu.matrix.push_pop():
        gpu.matrix.load_identity()
        for radius, color in ((_DOT + 1.5, _DARK), (_DOT, _LINE)):
            edge = [(x, y, middle.z) for x, y in circle(middle, radius * scale * pixel)]
            fill(edge, (*color, 1.0))


def register() -> None:
    lines = bpy.types.SpaceView3D.draw_handler_add(draw_lines, (), "WINDOW", "POST_VIEW")
    pen = bpy.types.WindowManager.draw_cursor_add(draw_pen, (), "VIEW_3D", "WINDOW")
    _handles.extend((lines, pen))


def unregister() -> None:
    if _handles:
        lines, pen = _handles
        bpy.types.SpaceView3D.draw_handler_remove(lines, "WINDOW")
        bpy.types.WindowManager.draw_cursor_remove(pen)
        _handles.clear()
    flow_pen.put_away()
    _guides.clear()
    flow_on_screen.forget()
