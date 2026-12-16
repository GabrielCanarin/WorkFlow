# Dragging a wire from a card socket. Blender only offers "drop on empty space to add a node" in its
# own node trees; in an add-on tree a wire dropped there just disappears. So a drag that starts on a
# canvas socket is drawn here, linked to the card it is dropped on, or opens the menu of cards that
# take it. Drags that start anywhere else go on to Blender.
import bpy
import gpu
from gpu_extras.batch import batch_for_shader

from ..canvas.cards import TREE_ID
from ..core.wiring import Point, card_at, socket_at, socket_point, wire_points
from ..services.canvas_wiring import cards_for, connect_to_card, hit_socket, read_canvas
from .add_linked_card import WF_CREATE_OT_add_linked_card

_WIRE_WIDTH = 3.0


def ui_scale(context: bpy.types.Context) -> float:
    # 0 without a window, as in background mode.
    return context.preferences.system.ui_scale or 1.0


def _draw_wire(operator: "WF_CREATE_OT_link_drag") -> None:
    start, end = operator.start, operator.end
    if not operator.from_output:
        start, end = end, start
    points = [(x, y, 0.0) for x, y in wire_points(start, end)]
    shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    batch = batch_for_shader(shader, "LINE_STRIP", {"pos": points})
    gpu.state.blend_set("ALPHA")
    shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
    shader.uniform_float("lineWidth", _WIRE_WIDTH)
    shader.uniform_float("color", operator.color)
    batch.draw(shader)
    gpu.state.blend_set("NONE")


class WF_CREATE_OT_link_drag(bpy.types.Operator):
    bl_idname = "wf_create.link_drag"
    bl_label = "Wire Cards"
    bl_description = (
        "Drag from a socket: drop on a card to wire it, or on empty space to add the next card"
    )
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        space = context.space_data
        return (
            space is not None
            and space.type == "NODE_EDITOR"
            and space.tree_type == TREE_ID
            and space.edit_tree is not None
            and context.region is not None
            and context.region.type == "WINDOW"
        )

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        region = context.region
        tree = context.space_data.edit_tree
        scale = ui_scale(context)
        press = region.view2d.region_to_view(
            event.mouse_prev_press_x - region.x, event.mouse_prev_press_y - region.y
        )
        canvas = read_canvas(tree, scale)
        hit = socket_at(canvas.boxes, press, scale)
        if hit is None:
            return {"PASS_THROUGH"}
        socket = hit_socket(canvas, hit)
        # Blender's own drag moves or removes a wire that already feeds an input.
        if not socket.is_output and socket.is_linked:
            return {"PASS_THROUGH"}
        self.tree_name = tree.name
        self.node_name = socket.node.name
        self.socket_id = socket.identifier
        self.from_output = socket.is_output
        self.start = socket_point(canvas.boxes[hit.card], hit.is_output, hit.index, scale)
        self.end = region.view2d.region_to_view(event.mouse_region_x, event.mouse_region_y)
        self.color = tuple(socket.draw_color(context, socket.node))
        self.handle = bpy.types.SpaceNodeEditor.draw_handler_add(
            _draw_wire, (self,), "WINDOW", "POST_VIEW"
        )
        context.window_manager.modal_handler_add(self)
        context.area.tag_redraw()
        return {"RUNNING_MODAL"}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"}:
            self.end = context.region.view2d.region_to_view(
                event.mouse_region_x, event.mouse_region_y
            )
            context.area.tag_redraw()
            return {"RUNNING_MODAL"}
        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            self._stop(context)
            return self._drop(context)
        if event.type in {"RIGHTMOUSE", "ESC"} and event.value == "PRESS":
            self._stop(context)
            return {"CANCELLED"}
        if event.type in {"WHEELUPMOUSE", "WHEELDOWNMOUSE", "MIDDLEMOUSE", "TRACKPADPAN"}:
            return {"PASS_THROUGH"}
        return {"RUNNING_MODAL"}

    def _stop(self, context: bpy.types.Context) -> None:
        bpy.types.SpaceNodeEditor.draw_handler_remove(self.handle, "WINDOW")
        context.area.tag_redraw()

    def _start_socket(self) -> tuple[bpy.types.NodeTree, bpy.types.NodeSocket] | None:
        # Names, not datablocks: the tree may have changed while the wire was dragged.
        tree = bpy.data.node_groups.get(self.tree_name)
        node = tree.nodes.get(self.node_name) if tree is not None else None
        if node is None:
            return None
        sockets = node.outputs if self.from_output else node.inputs
        socket = next((item for item in sockets if item.identifier == self.socket_id), None)
        return (tree, socket) if socket is not None else None

    def _drop(self, context: bpy.types.Context) -> set[str]:
        found = self._start_socket()
        if found is None:
            return {"CANCELLED"}
        tree, start = found
        scale = ui_scale(context)
        canvas = read_canvas(tree, scale)
        card = card_at(canvas.boxes, self.end, scale)
        if card is None:
            self._offer_cards(context, start, self.end)
            return {"CANCELLED"}
        if canvas.nodes[card] == start.node:
            return {"CANCELLED"}
        if connect_to_card(canvas, card, start, self.end, scale) is None:
            self.report({"INFO"}, f"{canvas.nodes[card].name} does not take {start.name}.")
            return {"CANCELLED"}
        return {"FINISHED"}

    def _offer_cards(
        self, context: bpy.types.Context, start: bpy.types.NodeSocket, drop: Point
    ) -> None:
        options = cards_for(start.bl_idname, start.is_output)
        if not options:
            self.report({"INFO"}, f"No card can be added from {start.name}.")
            return
        values = {
            "tree_name": self.tree_name,
            "node_name": self.node_name,
            "socket_id": self.socket_id,
            "from_output": self.from_output,
            "x": drop[0],
            "y": drop[1],
        }

        def draw(menu: bpy.types.UIPopupMenu, _context: bpy.types.Context) -> None:
            for card in options:
                properties = menu.layout.operator(
                    WF_CREATE_OT_add_linked_card.bl_idname, text=card.bl_label, icon=card.bl_icon
                )
                properties.card = card.bl_idname
                for name, value in values.items():
                    setattr(properties, name, value)

        context.window_manager.popup_menu(draw, title="Add and Wire", icon="ADD")
