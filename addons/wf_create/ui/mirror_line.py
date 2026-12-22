# The line over the selected mesh that shows where its mirrors divide it, in the colour of the axis.
import bpy
import gpu
import numpy
from gpu_extras.batch import batch_for_shader

from .. import sides_check
from ..core.mirror import AXES, Plane
from ..operators.generate_retopology import selected_source
from ..services.mesh_data import triangle_corners, vertex_positions
from ..services.retopology import needs_measuring
from ..services.surface_mirror import section

_WIDTH = 3.0
# What the mesh itself hides is still there, only faint.
_HIDDEN_ALPHA = 0.25
_handle: object | None = None


class _Sections:
    # Those of the last mesh drawn. Finding them again on every frame would be slow.
    def __init__(self) -> None:
        self._key: tuple | None = None
        self._lines: list[numpy.ndarray] = []

    def of(self, obj: bpy.types.Object) -> list[numpy.ndarray]:
        middle = tuple(obj.wf_create_retopology.mirror_at)
        settings = obj.wf_create_retopology
        key = (obj.session_uid, settings.measured_faces, tuple(settings.measured_places), middle)
        if key != self._key:
            points = vertex_positions(obj.data).astype(numpy.float64)
            triangles = triangle_corners(obj.data)
            self._lines = [
                section(points, triangles, Plane(axis, place)).reshape(-1, 3).astype(numpy.float32)
                for axis, place in enumerate(middle)
            ]
            self._key = key
        return self._lines


_sections = _Sections()


def draw() -> None:
    context = bpy.context
    if not context.space_data.overlay.show_overlays:
        return
    try:
        source = selected_source(context)
    except ValueError:
        return
    settings = source.wf_create_retopology
    if context.mode != "OBJECT" or not any(settings.mirror):
        return
    if needs_measuring(source):
        sides_check.ask()
        return

    theme = context.preferences.themes[0].user_interface
    shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
    shader.uniform_float("lineWidth", _WIDTH * context.preferences.system.ui_scale)
    gpu.state.blend_set("ALPHA")
    with gpu.matrix.push_pop():
        gpu.matrix.multiply_matrix(source.matrix_world)
        for axis, line in enumerate(_sections.of(source)):
            if not settings.mirror[axis] or not len(line):
                continue
            color = getattr(theme, f"axis_{AXES[axis].lower()}")
            batch = batch_for_shader(shader, "LINES", {"pos": line})
            for depth, alpha in (("NONE", _HIDDEN_ALPHA), ("LESS_EQUAL", 1.0)):
                gpu.state.depth_test_set(depth)
                shader.uniform_float("color", (*color, alpha))
                batch.draw(shader)
    gpu.state.depth_test_set("NONE")
    gpu.state.blend_set("NONE")


def register() -> None:
    global _handle  # noqa: PLW0603 - one draw handler for the whole add-on
    _handle = bpy.types.SpaceView3D.draw_handler_add(draw, (), "WINDOW", "POST_VIEW")


def unregister() -> None:
    global _handle  # noqa: PLW0603 - one draw handler for the whole add-on
    if _handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handle, "WINDOW")
        _handle = None
