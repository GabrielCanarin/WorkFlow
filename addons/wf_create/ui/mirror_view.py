# Over the selected mesh, a light tint on the part that is kept and mirrored, in the mixed colours
# of the axes, with a fine line where each mirror divides it.
from collections.abc import Sequence

import bpy
import gpu
import numpy
from mathutils import Color

from .. import redraw, sides_check
from ..core.mirror import AXES
from ..on_screen import heat_is_wanted, panel_is_open
from ..selection import selected_source, shown_mesh
from ..services.mesh_data import triangle_corners, vertex_positions
from ..services.retopology import few_places

Shade = tuple[float, float, float]

_TINT_ALPHA = 0.28
_LINE_PIXELS = 1.5
_FOLLOW_SECONDS = 0.2
_handle: object | None = None

_VERTEX = """
void main() {
    at = position;
    gl_Position = to_screen * vec4(position, 1.0);
    // Just in front of the same triangle drawn by Blender.
    gl_Position.z -= 2e-5 * gl_Position.w;
}
"""
_FRAGMENT = """
void main() {
    vec3 across = dFdx(at), down = dFdy(at);
    vec3 pixels = (at - middle.xyz) * side / max(sqrt(across * across + down * down), vec3(1e-12));
    vec3 kept = mix(vec3(1.0), smoothstep(-0.5, 0.5, pixels), abs(side));
    float inside = kept.x * kept.y * kept.z;
    if (inside <= 0.0) {
        discard;
    }
    vec3 lines = (1.0 - smoothstep(middle.w - 0.5, middle.w + 0.5, pixels)) * abs(side);
    float edge = max(lines.x, max(lines.y, lines.z));
    FragColor = vec4(tint.rgb, mix(tint.a, 1.0, edge) * inside);
}
"""


def _tint_shader() -> gpu.types.GPUShader:
    passed = gpu.types.GPUStageInterfaceInfo("wf_create_mirror")
    passed.smooth("VEC3", "at")
    info = gpu.types.GPUShaderCreateInfo()
    info.push_constant("MAT4", "to_screen")
    info.push_constant("VEC4", "tint")
    # Its last value is the width of the line. More values would not fit on every graphics card.
    info.push_constant("VEC4", "middle")
    info.push_constant("VEC3", "side")
    info.vertex_in(0, "VEC3", "position")
    info.vertex_out(passed)
    info.fragment_out(0, "VEC4", "FragColor")
    info.vertex_source(_VERTEX)
    info.fragment_source(_FRAGMENT)
    return gpu.shader.create_from_info(info)


def _surface_batch(mesh: bpy.types.Mesh) -> gpu.types.GPUBatch:
    layout = gpu.types.GPUVertFormat()
    layout.attr_add(id="position", comp_type="F32", len=3, fetch_mode="FLOAT")
    corners = gpu.types.GPUVertBuf(layout, len(mesh.vertices))
    corners.attr_fill("position", vertex_positions(mesh).astype(numpy.float32))
    triangles = triangle_corners(mesh).astype(numpy.int32)
    order = gpu.types.GPUIndexBuf(type="TRIS", seq=triangles)
    return gpu.types.GPUBatch(type="TRIS", buf=corners, elem=order)


class _Surface:
    # The last mesh drawn, kept on the graphics card. Sending it again on every frame would be slow.
    def __init__(self) -> None:
        self._shader: gpu.types.GPUShader | None = None
        self._key: tuple | None = None
        self._batch: gpu.types.GPUBatch | None = None

    def shader(self) -> gpu.types.GPUShader:
        if self._shader is None:
            self._shader = _tint_shader()
        return self._shader

    def batch(self, obj: bpy.types.Object, mesh: bpy.types.Mesh) -> gpu.types.GPUBatch:
        key = (obj.session_uid, len(mesh.polygons), few_places(mesh))
        if self._batch is None or key != self._key:
            self._batch, self._key = _surface_batch(mesh), key
        return self._batch

    def forget_mesh(self) -> None:
        self._key = self._batch = None

    def clear(self) -> None:
        self._shader = None
        self.forget_mesh()


class Views:
    # Blender redraws only the sidebar when its tab changes, which would leave the tint behind.
    def __init__(self) -> None:
        self._open: dict[int, bool] = {}

    def drawn(self, area: bpy.types.Area, scale: float) -> None:
        self._open[area.as_pointer()] = panel_is_open(area, scale)

    def refresh(self, areas: list[bpy.types.Area], scale: float) -> None:
        for area in areas:
            if self._open.get(area.as_pointer()) != panel_is_open(area, scale):
                area.tag_redraw()

    def clear(self) -> None:
        self._open.clear()


_surface = _Surface()
_views = Views()


def mixed(colors: Sequence[Shade]) -> Shade:
    # A plain average would turn red and green into a dull brown.
    total = [sum(channel) for channel in zip(*colors, strict=True)]
    brightest = max(value for color in colors for value in color)
    share = brightest / max(total)
    return (total[0] * share, total[1] * share, total[2] * share)


def follow_the_tab() -> float:
    _views.refresh(redraw.views(), bpy.context.preferences.system.ui_scale)
    return _FOLLOW_SECONDS


def draw() -> None:
    context = bpy.context
    scale = context.preferences.system.ui_scale
    _views.drawn(context.area, scale)
    if context.mode != "OBJECT":
        # The mesh may be about to change.
        _surface.forget_mesh()
        return
    wanted = context.window_manager.wf_create.show_mirror and panel_is_open(context.area, scale)
    if not (wanted and context.space_data.overlay.show_overlays):
        return
    try:
        source = selected_source(context)
    except ValueError:
        return
    if any(source.wf_create_retopology.mirror) and not sides_check.pending(source):
        _draw_tint(context, shown_mesh(context), source.wf_create_retopology)


def _draw_tint(
    context: bpy.types.Context, shown: bpy.types.Object, settings: bpy.types.PropertyGroup
) -> None:
    mesh = shown.evaluated_get(context.evaluated_depsgraph_get()).data
    if not mesh.polygons:
        return
    theme = context.preferences.themes[0].user_interface
    colors = []
    side = [0.0, 0.0, 0.0]
    for axis, name in enumerate(AXES):
        if settings.mirror[axis]:
            colors.append(tuple(getattr(theme, f"axis_{name.lower()}"))[:3])
            side[axis] = -1.0 if settings.mirror_below[axis] else 1.0
    tint = Color(mixed(colors)).from_srgb_to_scene_linear()
    width = _LINE_PIXELS * context.preferences.system.ui_scale

    shader, batch = _surface.shader(), _surface.batch(shown, mesh)
    shader.bind()
    shader.uniform_float("to_screen", context.region_data.perspective_matrix @ shown.matrix_world)
    shader.uniform_float("middle", (*settings.mirror_at, width))
    shader.uniform_float("side", side)
    # The colours of the heat map would change under a tint: there only the line stays.
    shader.uniform_float("tint", (*tint, 0 if heat_is_wanted(context) else _TINT_ALPHA))
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("LESS_EQUAL")
    # It lies in front of the mesh, where it would hide the lines drawn over it.
    gpu.state.depth_mask_set(False)
    batch.draw(shader)
    gpu.state.depth_mask_set(True)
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
    _surface.clear()
    _views.clear()
