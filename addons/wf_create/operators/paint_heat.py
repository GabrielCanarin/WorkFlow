# A stroke over the heat map, from the press of the mouse to its release. It only shows on the
# screen until then, so a large mesh is saved once.
import bpy
import numpy
from bpy_extras import view3d_utils

from .. import heat_reader
from ..core.heat import Brush, level_shares, places_between
from ..on_screen import brush_in_hand
from ..selection import selected_source, shown_mesh
from ..services.heat_paint import Dab
from ..services.heat_stroke import Stroke, keep_stroke
from ..services.retopology import facing_in_engine, mirror_planes

# How far apart the brush touches, in radii, and how much each touch does at full strength.
_SPACING, _TOUCH = 0.25, 0.5


class WF_CREATE_OT_paint_heat(bpy.types.Operator):
    bl_idname = "wf_create.paint_heat"
    bl_label = "Paint Heat Map"
    bl_description = "Paint where the quads are small. Shift paints where they are large"
    bl_options = {"UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return brush_in_hand(context) is not Brush.NONE

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        try:
            source = selected_source(context)
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self._brush = brush_in_hand(context)
        self._target = shown_mesh(context)
        self._seen = self._target.evaluated_get(context.evaluated_depsgraph_get())
        self._key = heat_reader.mesh_key(self._target, self._seen.data)
        shown = heat_reader.shown(self._key)
        if shown is None:
            self.report({"INFO"}, "The heat map is still being read")
            return {"CANCELLED"}
        shares = level_shares(source.wf_create_retopology.relief / 100)
        self._to_local, self._to_engine = shown.to_local, shown.to_local.inverted()
        self._stroke = Stroke(
            shown.ground(),
            heat_reader.paint_of(self._key, self._seen.data),
            lambda chosen: shown.levels[chosen] @ shares,
            mirror_planes(source, shown.to_local),
        )
        self._last = event.mouse_region_x, event.mouse_region_y
        self._touch(context, event, [self._last])
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"}:
            mouse = event.mouse_region_x, event.mouse_region_y
            spacing = max(1, _SPACING * context.window_manager.wf_create.brush_size)
            self._touch(context, event, places_between(self._last, mouse, spacing))
        elif event.type == "LEFTMOUSE" and event.value == "RELEASE":
            return self._finish(context)
        elif event.type in {"ESC", "RIGHTMOUSE"}:
            self.cancel(context)
            return {"CANCELLED"}
        return {"RUNNING_MODAL"}

    def cancel(self, context: bpy.types.Context) -> None:
        heat_reader.end_stroke()
        context.area.tag_redraw()

    def _finish(self, context: bpy.types.Context) -> set[str]:
        keep_stroke(self._stroke, selected_source(context), self._target, self._to_local)
        self.cancel(context)
        return {"FINISHED"}

    def _touch(
        self, context: bpy.types.Context, event: bpy.types.Event, places: list[tuple[float, float]]
    ) -> None:
        if not places:
            return
        heat = None if self._brush is Brush.BLEND else float(not event.shift)
        share = _TOUCH * context.window_manager.wf_create.brush_strength / 100 * event.pressure
        for place in places:
            dab = self._dab(context, place, share)
            if dab is not None:
                self._stroke.bring(dab, heat)
        self._last = places[-1]
        heat_reader.show_stroke(self._key, self._stroke.paint)
        context.area.tag_redraw()

    def _dab(
        self, context: bpy.types.Context, place: tuple[float, float], share: float
    ) -> Dab | None:
        region, view = context.region, context.region_data
        to_world = self._seen.matrix_world
        to_object = to_world.inverted()
        origin = to_object @ view3d_utils.region_2d_to_origin_3d(region, view, place)
        ahead = to_object.to_3x3() @ view3d_utils.region_2d_to_vector_3d(region, view, place)
        hit, where, normal, _ = self._seen.ray_cast(origin, ahead)
        if not hit:
            return None
        depth = to_world @ where
        beside = place[0] + context.window_manager.wf_create.brush_size, place[1]
        middle, edge = (
            view3d_utils.region_2d_to_location_3d(region, view, spot, depth)
            for spot in (place, beside)
        )
        # The engine sees the mesh one unit large, turned like the object.
        world_size = (to_world @ self._to_local).col[0].to_3d().length
        return Dab(
            numpy.array(self._to_engine @ where),
            facing_in_engine(numpy.array(normal), self._to_local),
            (edge - middle).length / world_size,
            share,
        )
