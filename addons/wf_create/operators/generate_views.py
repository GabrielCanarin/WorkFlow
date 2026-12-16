# The Views card: generate the ticked views (or one) from the user's image, load a view from a file
# instead, or clear one. Generated images reach the card on the main thread when the job ends.
import functools
import random
import uuid
from dataclasses import dataclass
from pathlib import Path

import bpy
from bpy.props import IntProperty, StringProperty
from bpy_extras.io_utils import ImportHelper

from .. import completion, state
from ..canvas.cards import (
    CLEAR_VIEW_ID,
    GENERATE_VIEWS_ID,
    LOAD_VIEW_ID,
    WF_CreateNodeViews,
    image_source,
)
from ..canvas.tree import find_card
from ..core.graphs import SEED_LIMIT
from ..core.profiles import Profile
from ..core.sides import VIEW_ORDER, View
from ..core.sources import FILE_FILTER, is_supported
from ..core.views import ViewsRequest
from ..runtime.jobs import JobState, Outcome


@dataclass(frozen=True)
class _Pending:
    token: str
    tree: str
    node: str
    run: state.Run[dict[View, Path]]


def finish_views(pending: _Pending, finished: JobState) -> None:
    card = find_card(bpy.context.blend_data, pending.tree, pending.node, WF_CreateNodeViews)
    # Another file may hold a card with the same names; only the card that started the run counts.
    if card is None or card.run_token != pending.token:
        return
    card.run_token = ""
    if finished.outcome is Outcome.CANCELLED:
        return
    if finished.outcome is not Outcome.DONE or pending.run.result is None:
        card.error = finished.error or "The views failed without saying why."
        return
    card.error = ""
    for view, path in pending.run.result.items():
        card.slot(view).path = str(path)
    if bpy.ops.ed.undo_push.poll():
        bpy.ops.ed.undo_push(message="Generate Views")


class _ViewOperator:
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    node_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    index: IntProperty(default=-1, options={"HIDDEN", "SKIP_SAVE"})

    def card(self, context: bpy.types.Context) -> WF_CreateNodeViews | None:
        card = find_card(context.blend_data, self.tree_name, self.node_name, WF_CreateNodeViews)
        if card is None:
            self.report({"ERROR"}, "Pick a Views card on the Create 3D canvas first.")
        return card

    def view(self) -> View:
        if not 0 <= self.index < len(VIEW_ORDER):
            raise ValueError(f"There is no view {self.index + 1}.")
        return VIEW_ORDER[self.index]


class WF_CREATE_OT_generate_views(_ViewOperator, bpy.types.Operator):
    bl_idname = GENERATE_VIEWS_ID
    bl_label = "Generate Views"
    bl_description = "Let the AI draw the ticked sides of the object from your image"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return state.session is not None and state.job is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        card = self.card(context)
        if card is None:
            return {"CANCELLED"}
        try:
            targets = (self.view(),) if self.index >= 0 else tuple(card.wanted())
            path = image_source(card)
            token = uuid.uuid4().hex
            request = ViewsRequest(
                reference=View(card.reference),
                targets=targets,
                seed=random.randrange(SEED_LIMIT),
                prefix=state.run_folder(token),
            )
            profile = Profile(context.window_manager.wf_create.profile)
            run, note = state.start_views(request, path, profile, token)
        except (RuntimeError, ValueError, OSError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        for view in targets:
            card.slot(view).use = True
        card.run_token = token
        card.error = ""
        pending = _Pending(token, card.id_data.name, card.name, run)
        completion.watch(functools.partial(finish_views, pending))
        if note is not None:
            self.report({"WARNING"}, note)
        self.report({"INFO"}, f"Generating {len(targets)} view(s)")
        return {"FINISHED"}


class WF_CREATE_OT_load_view(_ViewOperator, bpy.types.Operator, ImportHelper):
    bl_idname = LOAD_VIEW_ID
    bl_label = "Load View"
    bl_description = "Use an image of your own for this side of the object"

    filter_glob: StringProperty(default=FILE_FILTER, options={"HIDDEN"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        card = self.card(context)
        if card is None:
            return {"CANCELLED"}
        path = Path(self.filepath)
        try:
            view = self.view()
            if not is_supported(path):
                raise ValueError(f"Unsupported image type: {path.suffix or path.name}")
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        slot = card.slot(view)
        slot.path = str(path)
        slot.use = True
        self.report({"INFO"}, f"{view.label} view loaded: {path.name}")
        return {"FINISHED"}


class WF_CREATE_OT_clear_view(_ViewOperator, bpy.types.Operator):
    bl_idname = CLEAR_VIEW_ID
    bl_label = "Clear View"
    bl_description = "Remove this view's image from the card; the file stays on disk"

    def execute(self, context: bpy.types.Context) -> set[str]:
        card = self.card(context)
        if card is None:
            return {"CANCELLED"}
        try:
            view = self.view()
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        card.slot(view).path = ""
        return {"FINISHED"}


classes = (WF_CREATE_OT_generate_views, WF_CREATE_OT_load_view, WF_CREATE_OT_clear_view)
