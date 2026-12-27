# Over the selected mesh, where the quads will be small (red) and where they will be large (blue),
# and at the bottom of the view the largest quad beside the smallest one. The levels of the map stay
# on the graphics card: moving a slider only sends it a few numbers, so the colours follow at once.
import blf
import bpy
import gpu
import numpy
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Vector

from .. import heat_brush, heat_reader
from ..core.heat import Brush, example_sides, level_shares
from ..on_screen import brush_in_hand, heat_is_wanted
from ..selection import selected_source, shown_mesh
from ..services.mesh_data import triangle_corners, vertex_normals, vertex_positions

_LIGHT = (-0.3, 1.0, 0.6)
# In pixels: the quad of mean size, the bar between both, the gap beside it and the height above
# the bottom of the view.
_QUAD, _BAR, _GAP, _ABOVE = 26.0, 150.0, 12.0, 60.0
_TEXT_SIZE = 12.0
# How fast the colours part with the detail: three quarters of it use all of them.
_CONTRAST = 4 / 3
# How much of the colour to come covers the area of the brush, and how much of the edge is seen
# where the mirror repeats it.
_FILL, _REFLECTED = 0.75, 0.45
_handles: list[object] = []

_PALETTE = """
vec3 palette(float heat) {
    float place = clamp(heat, 0.0, 1.0) * 4.0;
    vec3 color = mix(vec3(0.13, 0.27, 0.78), vec3(0.10, 0.62, 0.80), clamp(place, 0.0, 1.0));
    color = mix(color, vec3(0.42, 0.80, 0.52), clamp(place - 1.0, 0.0, 1.0));
    color = mix(color, vec3(0.98, 0.78, 0.30), clamp(place - 2.0, 0.0, 1.0));
    return mix(color, vec3(0.93, 0.27, 0.22), clamp(place - 3.0, 0.0, 1.0));
}
"""
_OVER = """
void over(inout vec4 below, vec3 color, float amount) {
    amount = clamp(amount, 0.0, 1.0);
    float total = amount + below.a * (1.0 - amount);
    below = vec4(mix(below.rgb, color, amount / (total + 1e-6)), total);
}
"""
_HEAT_VERTEX = """
void main() {
    float map = dot(levels, shares) + last_level * amounts.x;
    heat = 0.5 + (map * (1.0 - paint.x) + paint.y - 0.5) * amounts.y;
    facing = normal;
    gl_Position = to_screen * vec4(position, 1.0);
    // Just in front of the same triangle drawn by Blender.
    gl_Position.z -= 2e-5 * gl_Position.w;
}
"""
_HEAT_FRAGMENT = (
    _PALETTE
    + """
void main() {
    vec3 normal = normalize(facing);
    float front = abs(dot(normal, eye.xyz));
    float lit = 0.5 + 0.5 * dot(normal, light.xyz);
    vec3 color = palette(heat) * (0.42 + 0.38 * front + 0.26 * lit) + 0.1 * pow(front, 24.0);
    FragColor = vec4(pow(color, vec3(2.2)), 1.0);
}
"""
)
_REACH_VERTEX = """
void main() {
    at = (position - middle.xyz) * stretch.xyz;
    toward = dot(normal, facing.xyz);
    gl_Position = to_screen * vec4(position, 1.0);
    // In front of the map, that is in front of the mesh.
    gl_Position.z -= 4e-5 * gl_Position.w;
}
"""
_REACH_FRAGMENT = (
    _PALETTE
    + _OVER
    + """
void main() {
    float away = length(at) / middle.w;
    float pixel = fwidth(away);
    if (toward <= 0.0 || away > 1.0 + 2.0 * pixel) {
        discard;
    }
    float inside = max(1.0 - away * away, 0.0);
    vec4 color = vec4(0.0);
    over(color, palette(facing.w), strength.x * smoothstep(0.0, 0.6, inside));
    float line = abs(away - 1.0) / pixel;
    over(color, vec3(0.0), 0.5 * strength.y * clamp(2.5 - line, 0.0, 1.0));
    over(color, vec3(1.0), strength.y * clamp(1.5 - line, 0.0, 1.0));
    FragColor = vec4(pow(color.rgb, vec3(2.2)), color.a);
}
"""
)
_EXAMPLE_VERTEX = """
void main() {
    at = position;
    gl_Position = to_screen * vec4(position + middle, 0.0, 1.0);
}
"""
_EXAMPLE_FRAGMENT = (
    _PALETTE
    + _OVER
    + """
float outside(vec2 place, vec2 half_size, float corner) {
    vec2 away = abs(place) - half_size + corner;
    return length(max(away, 0.0)) + min(max(away.x, away.y), 0.0) - corner;
}

void quad(inout vec4 below, vec2 place, float side, vec3 color, float pixel) {
    float edge = outside(place, vec2(side / 2.0), pixel);
    over(below, color, 0.38 * clamp(0.5 - edge, 0.0, 1.0));
    over(below, mix(color, vec3(1.0), 0.2), 1.2 * pixel - abs(edge + pixel) + 0.5);
    float corner = length(abs(place) - vec2(side / 2.0 - pixel));
    over(below, vec3(1.0), 3.0 * pixel - corner + 0.5);
}

void main() {
    float pixel = sizes.z, reach = sizes.w / 2.0;
    vec4 color = vec4(0.0);
    over(color, palette((at.x + reach) / (2.0 * reach)),
         0.5 - outside(at, vec2(reach, 2.0 * pixel), 2.0 * pixel));
    float gap = reach + GAP * pixel;
    quad(color, at + vec2(gap + sizes.x / 2.0, 0.0), sizes.x, palette(0.0) * 1.15, pixel);
    quad(color, at - vec2(gap + sizes.y / 2.0, 0.0), sizes.y, palette(1.0), pixel);
    FragColor = vec4(pow(color.rgb, vec3(2.2)), color.a);
}
""".replace("GAP", str(_GAP))
)


def _heat_shader() -> gpu.types.GPUShader:
    passed = gpu.types.GPUStageInterfaceInfo("wf_create_heat")
    passed.smooth("FLOAT", "heat")
    passed.smooth("VEC3", "facing")
    info = gpu.types.GPUShaderCreateInfo()
    # Exactly the 128 bytes every graphics card takes: `amounts` holds the share of the last level
    # and the contrast.
    info.push_constant("MAT4", "to_screen")
    for name in ("shares", "amounts", "eye", "light"):
        info.push_constant("VEC4", name)
    info.vertex_in(0, "VEC3", "position")
    info.vertex_in(1, "VEC3", "normal")
    info.vertex_in(2, "VEC4", "levels")
    info.vertex_in(3, "FLOAT", "last_level")
    info.vertex_in(4, "VEC2", "paint")
    info.vertex_out(passed)
    info.fragment_out(0, "VEC4", "FragColor")
    info.vertex_source(_HEAT_VERTEX)
    info.fragment_source(_HEAT_FRAGMENT)
    return gpu.shader.create_from_info(info)


def _reach_shader() -> gpu.types.GPUShader:
    passed = gpu.types.GPUStageInterfaceInfo("wf_create_reach")
    passed.smooth("VEC3", "at")
    passed.smooth("FLOAT", "toward")
    info = gpu.types.GPUShaderCreateInfo()
    # `middle` holds the radius too, `facing` the heat to come and `strength` how much of the fill
    # and of the edge is seen.
    info.push_constant("MAT4", "to_screen")
    for name in ("stretch", "middle", "facing", "strength"):
        info.push_constant("VEC4", name)
    info.vertex_in(0, "VEC3", "position")
    info.vertex_in(1, "VEC3", "normal")
    info.vertex_out(passed)
    info.fragment_out(0, "VEC4", "FragColor")
    info.vertex_source(_REACH_VERTEX)
    info.fragment_source(_REACH_FRAGMENT)
    return gpu.shader.create_from_info(info)


def _example_shader() -> gpu.types.GPUShader:
    passed = gpu.types.GPUStageInterfaceInfo("wf_create_example")
    passed.smooth("VEC2", "at")
    info = gpu.types.GPUShaderCreateInfo()
    info.push_constant("MAT4", "to_screen")
    # The sides of both quads, a pixel and the length of the bar.
    info.push_constant("VEC4", "sizes")
    info.push_constant("VEC2", "middle")
    info.vertex_in(0, "VEC2", "position")
    info.vertex_out(passed)
    info.fragment_out(0, "VEC4", "FragColor")
    info.vertex_source(_EXAMPLE_VERTEX)
    info.fragment_source(_EXAMPLE_FRAGMENT)
    return gpu.shader.create_from_info(info)


def _vertices(count: int, columns: dict[str, numpy.ndarray]) -> gpu.types.GPUVertBuf:
    layout = gpu.types.GPUVertFormat()
    for name, values in columns.items():
        length = 1 if values.ndim == 1 else values.shape[1]
        layout.attr_add(id=name, comp_type="F32", len=length, fetch_mode="FLOAT")
    vertices = gpu.types.GPUVertBuf(layout, count)
    for name, values in columns.items():
        vertices.attr_fill(name, numpy.ascontiguousarray(values, dtype=numpy.float32))
    return vertices


class _HeatBatch:
    # A stroke changes only the paint, so the rest of the mesh is sent to the card once.
    def __init__(self, mesh: bpy.types.Mesh, levels: numpy.ndarray) -> None:
        columns = {
            "position": vertex_positions(mesh),
            "normal": vertex_normals(mesh),
            "levels": levels[:, :-1],
            "last_level": levels[:, -1],
        }
        self._shape = _vertices(len(mesh.vertices), columns)
        self._order = gpu.types.GPUIndexBuf(type="TRIS", seq=triangle_corners(mesh))
        self._stamp: tuple[int, int] | None = None
        self._batch: gpu.types.GPUBatch | None = None

    def painted(self, key: heat_reader.Key, mesh: bpy.types.Mesh, mark: int) -> gpu.types.GPUBatch:
        stamp = heat_reader.paint_stamp(key, mark)
        if self._batch is None or stamp != self._stamp:
            paint = _vertices(len(mesh.vertices), {"paint": heat_reader.paint_of(key, mesh)})
            self._batch = gpu.types.GPUBatch(type="TRIS", buf=self._shape, elem=self._order)
            self._batch.vertbuf_add(paint)
            self._stamp = stamp
        return self._batch


_SHADERS = {"heat": _heat_shader, "reach": _reach_shader, "example": _example_shader}


class _OnCard:
    # What the graphics card keeps between two frames.
    def __init__(self) -> None:
        self.shaders: dict[str, gpu.types.GPUShader] = {}
        self._key: heat_reader.Key | None = None
        self._batch: _HeatBatch | None = None

    def shader(self, name: str) -> gpu.types.GPUShader:
        if name not in self.shaders:
            self.shaders[name] = _SHADERS[name]()
        return self.shaders[name]

    def batch(
        self, key: heat_reader.Key, mesh: bpy.types.Mesh, mark: int
    ) -> gpu.types.GPUBatch | None:
        shown = heat_reader.shown(key)
        if shown is None:
            return None
        if self._batch is None or key != self._key:
            self._batch, self._key = _HeatBatch(mesh, shown.levels), key
        return self._batch.painted(key, mesh, mark)

    def clear(self) -> None:
        self.shaders = {}
        self._key = self._batch = None


_on_card = _OnCard()


def _painted(context: bpy.types.Context) -> tuple[bpy.types.Object, bpy.types.Object] | None:
    # The mesh on screen and the one that holds its settings.
    if context.mode != "OBJECT" or not heat_is_wanted(context):
        return None
    try:
        source = selected_source(context)
    except ValueError:
        return None
    return shown_mesh(context), source


def draw_heat() -> None:
    context = bpy.context
    if context.mode != "OBJECT" and context.active_object is not None:
        # The meshes may be about to change.
        for obj in {context.active_object, *context.objects_in_mode}:
            heat_reader.forget(obj)
        _on_card.clear()
        return
    painted = _painted(context)
    if painted is None:
        return
    shown, source = painted
    mesh = shown.evaluated_get(context.evaluated_depsgraph_get()).data
    if not mesh.polygons:
        return
    settings = source.wf_create_retopology
    key = heat_reader.mesh_key(shown, mesh)
    batch = _on_card.batch(key, mesh, settings.paint_mark)
    if batch is None:
        return
    *shares, last = level_shares(settings.relief / 100)
    turn = (
        shown.matrix_world.to_3x3().inverted_safe() @ context.region_data.view_rotation.to_matrix()
    )
    shader = _on_card.shader("heat")
    shader.bind()
    shader.uniform_float("to_screen", context.region_data.perspective_matrix @ shown.matrix_world)
    shader.uniform_float("shares", shares)
    shader.uniform_float("amounts", (last, _CONTRAST * settings.detail / 100, 0, 0))
    shader.uniform_float("eye", (*(turn @ Vector((0, 0, 1))).normalized(), 0))
    shader.uniform_float("light", (*(turn @ Vector(_LIGHT)).normalized(), 0))
    gpu.state.depth_test_set("LESS_EQUAL")
    gpu.state.depth_mask_set(True)
    batch.draw(shader)
    gpu.state.depth_mask_set(False)
    aim = heat_brush.aim()
    if aim is not None and aim.key == key and brush_in_hand(context) is not Brush.NONE:
        contrast = _CONTRAST * settings.detail / 100
        _draw_reach(
            aim, batch, context.region_data.perspective_matrix @ shown.matrix_world, contrast
        )
    gpu.state.depth_test_set("NONE")


def _draw_reach(
    aim: heat_brush.Aim, batch: gpu.types.GPUBatch, to_screen: Matrix, contrast: float
) -> None:
    # Before the press it fills the area with the colour to come; during the stroke only the edge
    # stays, so that the paint itself is seen.
    turned = aim.to_local.to_3x3()
    inside_out = -1 if turned.determinant() < 0 else 1
    to_engine = aim.to_local.inverted()
    shader = _on_card.shader("reach")
    shader.bind()
    shader.uniform_float("to_screen", to_screen)
    shader.uniform_float("stretch", (*(to_engine[axis][axis] for axis in range(3)), 0))
    gpu.state.blend_set("ALPHA")
    for index, dab in enumerate(aim.dabs):
        goal = float(numpy.mean(dab.heat))
        middle = aim.to_local @ Vector(dab.centre)
        facing = inside_out * (turned @ Vector(dab.facing))
        shader.uniform_float("middle", (*middle, dab.radius))
        shader.uniform_float("facing", (*facing, 0.5 + (goal - 0.5) * contrast))
        fill = 0.0 if aim.painting else _FILL
        shader.uniform_float("strength", (fill, 1.0 if index == 0 else _REFLECTED, 0, 0))
        batch.draw(shader)
    gpu.state.blend_set("NONE")


def draw_example() -> None:
    context = bpy.context
    painted = _painted(context)
    if painted is None:
        return
    scale = context.preferences.system.ui_scale
    middle = _middle_of_the_view(context), _ABOVE * scale
    shown, source = painted
    if heat_reader.reading():
        _draw_text("Reading the shape", middle, scale)
        return
    mesh = shown.evaluated_get(context.evaluated_depsgraph_get()).data
    if heat_reader.has_failed(heat_reader.mesh_key(shown, mesh)):
        _draw_text("This shape could not be read", middle, scale)
        return
    largest, smallest = example_sides(source.wf_create_retopology.detail / 100)
    reach, tall = (_BAR + 6 * _QUAD) * scale, 2 * _QUAD * scale
    corners = [(-reach, -tall), (reach, -tall), (-reach, tall), (reach, tall)]
    shader = _on_card.shader("example")
    matrix = gpu.matrix.get_projection_matrix() @ gpu.matrix.get_model_view_matrix()
    shader.bind()
    shader.uniform_float("to_screen", matrix)
    shader.uniform_float("middle", middle)
    side = _QUAD * scale
    shader.uniform_float("sizes", (side * largest, side * smallest, scale, _BAR * scale))
    gpu.state.blend_set("ALPHA")
    batch_for_shader(shader, "TRI_STRIP", {"position": corners}).draw(shader)
    gpu.state.blend_set("NONE")


def _middle_of_the_view(context: bpy.types.Context) -> float:
    # The toolbar and the sidebar lie over the view when they are see-through.
    left, right = context.region.x, context.region.x + context.region.width
    for region in context.area.regions:
        if region.type == "UI":
            right = min(right, region.x)
        elif region.type == "TOOLS":
            left = max(left, region.x + region.width)
    return (left + right) / 2 - context.region.x


def _draw_text(text: str, middle: tuple[float, float], scale: float) -> None:
    font = 0
    blf.size(font, _TEXT_SIZE * scale)
    blf.color(font, 1, 1, 1, 0.8)
    width, _ = blf.dimensions(font, text)
    blf.position(font, middle[0] - width / 2, middle[1], 0)
    blf.draw(font, text)


def register() -> None:
    add = bpy.types.SpaceView3D.draw_handler_add
    _handles.append(add(draw_heat, (), "WINDOW", "POST_VIEW"))
    _handles.append(add(draw_example, (), "WINDOW", "POST_PIXEL"))


def unregister() -> None:
    while _handles:
        bpy.types.SpaceView3D.draw_handler_remove(_handles.pop(), "WINDOW")
    _on_card.clear()
