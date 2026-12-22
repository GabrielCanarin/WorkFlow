# Over the selected mesh, in the colour of each axis: the line where a mirror divides it, and an
# arrow from the side that is kept to the one made from it.
import bpy
import gpu
import numpy
from gpu_extras.batch import batch_for_shader

from .. import redraw, sides_check
from ..core.mirror import ABOVE, AXES, KEPT_SIDE, Plane, Point, arrow
from ..operators.generate_retopology import selected_source
from ..services.mesh_data import triangle_corners, vertex_positions
from ..services.retopology import needs_measuring
from ..services.surface_mirror import section
from .retopology_panel import WF_CREATE_PT_retopology

_WIDTH = 3.0
# What the mesh itself hides is still there, only faint.
_HIDDEN_ALPHA = 0.25
_FOLLOW_SECONDS = 0.2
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


def panel_is_open(area: bpy.types.Area) -> bool:
    return area.spaces.active.show_region_ui and any(
        region.active_panel_category == WF_CREATE_PT_retopology.bl_category
        for region in area.regions
        if region.type == "UI"
    )


class Views:
    # Blender redraws only the sidebar when its tab changes, which would leave the line behind.
    def __init__(self) -> None:
        self._open: dict[int, bool] = {}

    def drawn(self, area: bpy.types.Area) -> None:
        self._open[area.as_pointer()] = panel_is_open(area)

    def refresh(self, areas: list[bpy.types.Area]) -> None:
        for area in areas:
            if self._open.get(area.as_pointer()) != panel_is_open(area):
                area.tag_redraw()


_sections = _Sections()
_views = Views()


def _arrow_over(obj: bpy.types.Object, axis: int) -> list[Point]:
    settings = obj.wf_create_retopology
    side = 1 if getattr(settings, KEPT_SIDE[axis]) == ABOVE else -1
    corners = [tuple(corner) for corner in obj.bound_box]
    return arrow(Plane(axis, settings.mirror_at[axis], side), min(corners), max(corners))


def follow_the_tab() -> float:
    _views.refresh(redraw.views())
    return _FOLLOW_SECONDS


def draw() -> None:
    context = bpy.context
    _views.drawn(context.area)
    if not (context.space_data.overlay.show_overlays and panel_is_open(context.area)):
        return
    if not context.window_manager.wf_create.show_mirror:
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
            strokes = _arrow_over(source, axis)
            gpu.state.depth_test_set("NONE")
            shader.uniform_float("color", (*color, 1.0))
            batch_for_shader(shader, "LINES", {"pos": strokes}).draw(shader)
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
    bpy.app.timers.register(follow_the_tab, persistent=True)


def unregister() -> None:
    global _handle  # noqa: PLW0603 - one draw handler for the whole add-on
    if bpy.app.timers.is_registered(follow_the_tab):
        bpy.app.timers.unregister(follow_the_tab)
    if _handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handle, "WINDOW")
        _handle = None
