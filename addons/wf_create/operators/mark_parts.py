# Mark on Image: opens one copy of the Parts card's image in its own Image Editor window, where a
# left click adds a point to the picked part, a right click removes the nearest one, 1 to 9 pick
# another part and Esc or Enter close. Every part draws its points in its own colour.
import itertools
import math

import bpy
import gpu
from bpy.props import StringProperty
from gpu_extras.batch import batch_for_shader

from .. import redraw
from ..canvas.cards import MARK_PARTS_ID, WF_CreateNodeParts, image_source, wired_image
from ..canvas.tree import find_card
from ..core.marking import nearest_point, to_pixel

MARK_POINTS_ID = "wf_create.mark_points"
_POINT_RADIUS = 6.0
_PICK_RADIUS = 15.0
_SEGMENTS = 16
_NUMBER_KEYS = ("ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE")
_HELP = "Left click: add point   Right click: remove   1-9: pick part   Esc: done"


def _card(tree_name: str, node_name: str) -> WF_CreateNodeParts | None:
    return find_card(bpy.data, tree_name, node_name, WF_CreateNodeParts)


def _to_region(
    region: bpy.types.Region, point: tuple[int, int], size: tuple[int, int]
) -> tuple[float, float]:
    width, height = size
    return region.view2d.view_to_region(point[0] / width, 1.0 - point[1] / height, clip=False)


def _circle(center: tuple[float, float], radius: float) -> list[tuple[float, float]]:
    x, y = center
    rim = [
        (
            x + radius * math.cos(2 * math.pi * step / _SEGMENTS),
            y + radius * math.sin(2 * math.pi * step / _SEGMENTS),
        )
        for step in range(_SEGMENTS + 1)
    ]
    return [vertex for a, b in itertools.pairwise(rim) for vertex in (center, a, b)]


def _draw(tree_name: str, node_name: str, image_name: str) -> None:
    space = bpy.context.space_data
    card = _card(tree_name, node_name)
    image = bpy.data.images.get(image_name)
    if card is None or image is None or space.image != image or not image.size[0]:
        return
    region = bpy.context.region
    size = tuple(image.size)
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    gpu.state.blend_set("ALPHA")
    for index, item in enumerate(card.items):
        active = index == card.active_part
        radius = _POINT_RADIUS * (1.4 if active else 1.0)
        for point in item.points:
            center = _to_region(region, (point.x, point.y), size)
            for color, extra in (((0.0, 0.0, 0.0, 1.0), 2.0), ((*item.color, 1.0), 0.0)):
                batch = batch_for_shader(shader, "TRIS", {"pos": _circle(center, radius + extra)})
                shader.uniform_float("color", color)
                batch.draw(shader)
    gpu.state.blend_set("NONE")


class WF_CREATE_OT_mark_points(bpy.types.Operator):
    bl_idname = MARK_POINTS_ID
    bl_label = "Mark Points"
    bl_description = "Click points on the image to show where each part is"
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    tree_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    node_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    image_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if context.area is None or context.area.type != "IMAGE_EDITOR":
            self.report({"ERROR"}, "Mark points from an Image Editor.")
            return {"CANCELLED"}
        self._area = context.area
        self._handle = bpy.types.SpaceImageEditor.draw_handler_add(
            _draw, (self.tree_name, self.node_name, self.image_name), "WINDOW", "POST_PIXEL"
        )
        self._header(context)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        card = _card(self.tree_name, self.node_name)
        image = bpy.data.images.get(self.image_name)
        if card is None or image is None:
            return self._finish(context)
        if event.value != "PRESS":
            return {"PASS_THROUGH"}
        if event.type in {"ESC", "RET"}:
            return self._finish(context)
        if event.type in _NUMBER_KEYS:
            self._pick(context, card, _NUMBER_KEYS.index(event.type))
            return {"RUNNING_MODAL"}
        if event.type in {"LEFTMOUSE", "RIGHTMOUSE"}:
            return self._click(card, image, event)
        return {"PASS_THROUGH"}

    def _pick(self, context: bpy.types.Context, card: WF_CreateNodeParts, index: int) -> None:
        if index < len(card.items):
            card.active_part = index
            self._header(context)
            self._refresh()

    def _click(
        self, card: WF_CreateNodeParts, image: bpy.types.Image, event: bpy.types.Event
    ) -> set[str]:
        region = self._region_under(event)
        if region is None or not 0 <= card.active_part < len(card.items):
            return {"PASS_THROUGH"}
        spot = (event.mouse_x - region.x, event.mouse_y - region.y)
        size = tuple(image.size)
        points = card.items[card.active_part].points
        if event.type == "LEFTMOUSE":
            pixel = to_pixel(region.view2d.region_to_view(*spot), size)
            if pixel is None:
                return {"PASS_THROUGH"}
            point = points.add()
            point.x, point.y = pixel
        else:
            placed = {
                (row, index): _to_region(region, (point.x, point.y), size)
                for row, item in enumerate(card.items)
                for index, point in enumerate(item.points)
            }
            found = nearest_point(placed, spot, _PICK_RADIUS)
            if found is None:
                return {"RUNNING_MODAL"}
            row, index = found
            card.items[row].points.remove(index)
        self._refresh()
        return {"RUNNING_MODAL"}

    def cancel(self, context: bpy.types.Context) -> None:
        self._remove_handler()

    def _region_under(self, event: bpy.types.Event) -> bpy.types.Region | None:
        for region in self._area.regions:
            inside_x = region.x <= event.mouse_x < region.x + region.width
            inside_y = region.y <= event.mouse_y < region.y + region.height
            if region.type == "WINDOW" and inside_x and inside_y:
                return region
        return None

    def _header(self, context: bpy.types.Context) -> None:
        card = _card(self.tree_name, self.node_name)
        if card is None or not len(card.items):
            self._area.header_text_set("Add a part on the Parts card first.   " + _HELP)
            return
        index = min(card.active_part, len(card.items) - 1)
        name = card.items[index].name.strip() or f"part {index + 1}"
        self._area.header_text_set(f"Marking {index + 1}: {name}   {_HELP}")

    def _refresh(self) -> None:
        self._area.tag_redraw()
        redraw.redraw_all()

    def _finish(self, context: bpy.types.Context) -> set[str]:
        self._remove_handler()
        self._area.header_text_set(None)
        self._area.tag_redraw()
        redraw.redraw_all()
        return {"FINISHED"}

    def _remove_handler(self) -> None:
        if getattr(self, "_handle", None) is not None:
            bpy.types.SpaceImageEditor.draw_handler_remove(self._handle, "WINDOW")
            self._handle = None


class WF_CREATE_OT_mark_parts(bpy.types.Operator):
    bl_idname = MARK_PARTS_ID
    bl_label = "Open Image"
    bl_description = "Open a copy of the image in its own window to click points on each part"
    bl_options = {"REGISTER", "INTERNAL"}

    tree_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    node_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        card = find_card(context.blend_data, self.tree_name, self.node_name, WF_CreateNodeParts)
        if card is None:
            self.report({"ERROR"}, "Pick a Parts card on the Create 3D canvas first.")
            return {"CANCELLED"}
        try:
            path = image_source(wired_image(card))
            image = bpy.data.images.load(str(path), check_existing=True)
        except (RuntimeError, ValueError, OSError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        if not len(card.items):
            card.add_part()
        before = set(context.window_manager.windows)
        bpy.ops.wm.window_new()
        window = next((w for w in context.window_manager.windows if w not in before), None)
        if window is None:
            self.report({"ERROR"}, "Blender did not open a new window.")
            return {"CANCELLED"}
        area = max(window.screen.areas, key=lambda area: area.width * area.height)
        area.type = "IMAGE_EDITOR"
        area.spaces.active.image = image
        region = next(region for region in area.regions if region.type == "WINDOW")
        with context.temp_override(window=window, area=area, region=region):
            bpy.ops.image.view_all(fit_view=True)
            bpy.ops.wf_create.mark_points(
                "INVOKE_DEFAULT",
                tree_name=card.id_data.name,
                node_name=card.name,
                image_name=image.name,
            )
        return {"FINISHED"}


classes = (WF_CREATE_OT_mark_points, WF_CREATE_OT_mark_parts)
