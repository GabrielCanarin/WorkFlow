# A soft colour over each part that the cuts divide the model into, the same for two that are each
# other's reflection.
import bpy
import gpu
import numpy

from ..on_screen import lines_are_wanted
from ..parts_on_screen import Parts, parts_on_screen
from ..selection import selected_source, shown_mesh
from .strokes import nearer

# Parts side by side are seldom alike in size, so the colours go by size, far apart one after the
# other.
_COLORS = (
    (0.28, 0.56, 1.00),
    (1.00, 0.52, 0.30),
    (0.36, 0.85, 0.52),
    (0.80, 0.48, 1.00),
    (1.00, 0.82, 0.30),
    (0.25, 0.85, 0.90),
    (1.00, 0.45, 0.66),
    (0.66, 0.78, 0.36),
)
# Enough to tell the parts apart, and faint enough to still see the model.
_ALPHA = 0.3
# In front of the mesh that Blender draws, in pixels, and behind the lines over it.
_CLOSER = 1.0
_handles: list[object] = []


class _OnCard:
    # The last parts drawn, kept on the graphics card.
    parts: Parts | None = None
    batch: gpu.types.GPUBatch | None = None


_on_card = _OnCard()


def draw() -> None:
    context = bpy.context
    if context.mode != "OBJECT" or not lines_are_wanted(context):
        return
    try:
        source = selected_source(context)
    except ValueError:
        return
    evaluated = source.evaluated_get(context.evaluated_depsgraph_get())
    parts = parts_on_screen(source, evaluated)
    if parts is None or not parts.shades.any():
        return
    if parts is not _on_card.parts:
        _on_card.parts, _on_card.batch = parts, _batch_of(parts)
    shader = gpu.shader.from_builtin("SMOOTH_COLOR")
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("LESS_EQUAL")
    gpu.state.depth_mask_set(False)
    gpu.state.face_culling_set("BACK")
    with gpu.matrix.push_pop():
        view = nearer(context.preferences.system.ui_scale * _CLOSER)
        gpu.matrix.load_matrix(view @ gpu.matrix.get_model_view_matrix())
        gpu.matrix.multiply_matrix(shown_mesh(context).matrix_world)
        _on_card.batch.draw(shader)
    gpu.state.face_culling_set("NONE")
    gpu.state.depth_mask_set(True)
    gpu.state.depth_test_set("NONE")
    gpu.state.blend_set("NONE")


def _batch_of(parts: Parts) -> gpu.types.GPUBatch:
    shade = numpy.zeros(len(parts.points), dtype=numpy.int64)
    shade[parts.triangles.ravel()] = numpy.repeat(parts.shades, 3)
    colors = numpy.full((len(shade), 4), _ALPHA, dtype=numpy.float32)
    colors[:, :3] = numpy.array(_COLORS)[shade % len(_COLORS)]
    layout = gpu.types.GPUVertFormat()
    layout.attr_add(id="pos", comp_type="F32", len=3, fetch_mode="FLOAT")
    layout.attr_add(id="color", comp_type="F32", len=4, fetch_mode="FLOAT")
    corners = gpu.types.GPUVertBuf(layout, len(shade))
    corners.attr_fill("pos", parts.points.astype(numpy.float32))
    corners.attr_fill("color", colors)
    order = gpu.types.GPUIndexBuf(type="TRIS", seq=parts.triangles.astype(numpy.int32))
    return gpu.types.GPUBatch(type="TRIS", buf=corners, elem=order)


def register() -> None:
    _handles.append(bpy.types.SpaceView3D.draw_handler_add(draw, (), "WINDOW", "POST_VIEW"))


def unregister() -> None:
    while _handles:
        bpy.types.SpaceView3D.draw_handler_remove(_handles.pop(), "WINDOW")
    _on_card.parts = _on_card.batch = None
