# Shared modal loop: polls the background job on a timer and finishes when it stops.
import bpy

from .. import detection, state

_TIMER_SECONDS = 0.25


class JobModal:
    _timer: bpy.types.Timer | None = None
    done_message = "Done"

    def begin_modal(self, context: bpy.types.Context) -> set[str]:
        manager = context.window_manager
        self._timer = manager.event_timer_add(_TIMER_SECONDS, window=context.window)
        manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event) -> set[str]:
        if event.type == "ESC":
            state.job.cancel()
            return {"RUNNING_MODAL"}
        if event.type != "TIMER":
            return {"PASS_THROUGH"}

        _redraw(context)
        snapshot = state.job.snapshot()
        if snapshot.running:
            return {"RUNNING_MODAL"}

        self._end(context)
        detection.refresh_engine(context)
        if snapshot.error is not None:
            self.report({"ERROR"}, snapshot.error)
            return {"CANCELLED"}
        if snapshot.message == "Cancelled":
            self.report({"WARNING"}, "Cancelled")
            return {"CANCELLED"}
        self.report({"INFO"}, self.done_message)
        return {"FINISHED"}

    def cancel(self, context: bpy.types.Context) -> None:
        self._end(context)

    def _end(self, context: bpy.types.Context) -> None:
        if self._timer is not None:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None
        _redraw(context)


def _redraw(context: bpy.types.Context) -> None:
    screen = context.screen
    if screen is None:
        return
    for area in screen.areas:
        if area.type == "VIEW_3D":
            area.tag_redraw()
