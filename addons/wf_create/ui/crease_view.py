# The creases of the model that the quads will follow, over it while the Settings are on screen,
# with the one under the eraser standing out and the erased ones faint.
import bpy
import gpu

from .. import completion, crease_eraser, crease_reader
from ..core.heat import Brush
from ..on_screen import creases_are_wanted, eraser_in_hand
from ..selection import selected_source, shown_mesh
from .brush_cursor import draw_badge
from .strokes import Guides, middle_of_the_view, nearer, write

_CREASE, _LEAVING = (1.0, 0.72, 0.20), (1.0, 0.30, 0.26)
_ERASED, _FAINT = (1.0, 1.0, 1.0), 0.3
# In pixels, above the bottom of the view.
_ABOVE = 60.0
_handles: list[object] = []
_cursors: list[object] = []
_guides = Guides()


def _source(context: bpy.types.Context) -> bpy.types.Object | None:
    if context.mode != "OBJECT" or not creases_are_wanted(context):
        return None
    try:
        return selected_source(context)
    except ValueError:
        return None


def draw_creases() -> None:
    context = bpy.context
    source = _source(context)
    if source is None:
        return
    creases = crease_reader.creases(source, context.evaluated_depsgraph_get())
    if not creases:
        return
    erasing = eraser_in_hand(context)
    aimed = crease_eraser.aimed() if erasing else None
    scale = context.preferences.system.ui_scale
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("LESS_EQUAL")
    # The dark edge would hide parts of the line it belongs to.
    gpu.state.depth_mask_set(False)
    with gpu.matrix.push_pop():
        gpu.matrix.load_matrix(nearer(scale) @ gpu.matrix.get_model_view_matrix())
        gpu.matrix.multiply_matrix(shown_mesh(context).matrix_world)
        near = [crease for crease in creases if crease.number == aimed]
        others = [crease for crease in creases if crease.number != aimed]
        if erasing:
            _draw([crease for crease in others if crease.erased], _ERASED, _FAINT, scale)
        _draw([crease for crease in others if not crease.erased], _CREASE, 1.0, scale)
        if near:
            _draw(near, _CREASE if near[0].erased else _LEAVING, 1.0, scale)
    gpu.state.depth_mask_set(True)
    gpu.state.depth_test_set("NONE")
    gpu.state.blend_set("NONE")


def _draw(
    creases: list[crease_reader.Crease],
    color: tuple[float, float, float],
    strength: float,
    scale: float,
) -> None:
    _guides.draw([crease.points for crease in creases], color, strength, scale)


def draw_words() -> None:
    context = bpy.context
    source = _source(context)
    if source is None or completion.quads_are_coming():
        return
    depsgraph = context.evaluated_depsgraph_get()
    if crease_reader.creases(source, depsgraph) is not None:
        return
    failed = crease_reader.has_failed(source, depsgraph)
    words = "The creases could not be read" if failed else "Reading the creases"
    scale = context.preferences.system.ui_scale
    write(words, (middle_of_the_view(context), _ABOVE * scale), scale)


def draw_eraser(mouse: tuple[int, int]) -> None:
    context = bpy.context
    if not eraser_in_hand(context):
        crease_eraser.put_away()
        return
    number, source = crease_eraser.aimed(), _source(context)
    if number is None or source is None:
        return
    creases = crease_reader.creases(source, context.evaluated_depsgraph_get()) or ()
    aimed = next((crease for crease in creases if crease.number == number), None)
    if aimed is None:
        return
    gpu.state.blend_set("ALPHA")
    scale = context.preferences.system.ui_scale
    draw_badge(mouse, scale, Brush.PAINT, fewer=not aimed.erased)
    gpu.state.blend_set("NONE")


def register() -> None:
    add = bpy.types.SpaceView3D.draw_handler_add
    _handles.append(add(draw_creases, (), "WINDOW", "POST_VIEW"))
    _handles.append(add(draw_words, (), "WINDOW", "POST_PIXEL"))
    _cursors.append(bpy.types.WindowManager.draw_cursor_add(draw_eraser, (), "VIEW_3D", "WINDOW"))


def unregister() -> None:
    while _handles:
        bpy.types.SpaceView3D.draw_handler_remove(_handles.pop(), "WINDOW")
    while _cursors:
        bpy.types.WindowManager.draw_cursor_remove(_cursors.pop())
    crease_eraser.put_away()
    _guides.clear()
