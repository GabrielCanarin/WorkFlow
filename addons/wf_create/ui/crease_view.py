# The creases of the model that the quads will follow, over it while the Settings are on screen.
import bpy
import gpu

from .. import completion, crease_reader
from ..on_screen import creases_are_wanted
from ..selection import selected_source, shown_mesh
from .strokes import guide, middle_of_the_view, nearer, write

_CREASE = (1.0, 0.72, 0.20)
# In pixels, above the bottom of the view.
_ABOVE = 60.0
_handles: list[object] = []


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
    lines = crease_reader.creases(source, context.evaluated_depsgraph_get())
    if not lines:
        return
    scale = context.preferences.system.ui_scale
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("LESS_EQUAL")
    # The dark edge would hide parts of the line it belongs to.
    gpu.state.depth_mask_set(False)
    with gpu.matrix.push_pop():
        gpu.matrix.load_matrix(nearer(scale) @ gpu.matrix.get_model_view_matrix())
        gpu.matrix.multiply_matrix(shown_mesh(context).matrix_world)
        for line in lines:
            guide(line, _CREASE, 1.0, scale)
    gpu.state.depth_mask_set(True)
    gpu.state.depth_test_set("NONE")
    gpu.state.blend_set("NONE")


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


def register() -> None:
    add = bpy.types.SpaceView3D.draw_handler_add
    _handles.append(add(draw_creases, (), "WINDOW", "POST_VIEW"))
    _handles.append(add(draw_words, (), "WINDOW", "POST_PIXEL"))


def unregister() -> None:
    while _handles:
        bpy.types.SpaceView3D.draw_handler_remove(_handles.pop(), "WINDOW")
