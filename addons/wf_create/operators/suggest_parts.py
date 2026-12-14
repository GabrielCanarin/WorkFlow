# Suggest Parts on the Parts card: the vision model lists the parts it sees; when the job ends the
# list fills the card's rows, keeping rows the user typed or generated.
import functools
import uuid
from dataclasses import dataclass

import bpy
from bpy.props import StringProperty

from .. import completion, state
from ..canvas.cards import SUGGEST_PARTS_ID, WF_CreateNodeParts, image_source, wired_image
from ..canvas.tree import find_card
from ..core.part_prompts import Suggestion
from ..core.profiles import Profile
from ..runtime.jobs import JobState, Outcome


@dataclass(frozen=True)
class _Pending:
    token: str
    tree: str
    node: str
    run: state.Run[Suggestion]


def fill_rows(card: WF_CreateNodeParts, names: list[str]) -> None:
    # Only untouched rows from an earlier suggestion give way; anything the user typed or generated
    # stays.
    for index in reversed(range(len(card.items))):
        item = card.items[index]
        if item.suggested and not item.card:
            card.items.remove(index)
    present = {item.name.strip().lower() for item in card.items}
    for name in names:
        if name.lower() not in present:
            card.add_part(name).suggested = True


def finish_suggest(pending: _Pending, finished: JobState) -> None:
    card = find_card(bpy.context.blend_data, pending.tree, pending.node, WF_CreateNodeParts)
    if card is None or card.run_token != pending.token:
        return
    card.run_token = ""
    if finished.outcome is Outcome.CANCELLED:
        return
    suggestion = pending.run.result if finished.outcome is Outcome.DONE else None
    if suggestion is not None and suggestion.subject is not None:
        card.subject = suggestion.subject.name
        card.subject_kind = suggestion.subject.kind.value
    if suggestion is None or not suggestion.names:
        card.error = finished.error or (
            "Nothing to take apart: wire the Image card straight to a 3D card, or add parts "
            "by hand."
        )
        return
    fill_rows(card, list(suggestion.names))
    if bpy.ops.ed.undo_push.poll():
        bpy.ops.ed.undo_push(message="Suggest Parts")


class WF_CREATE_OT_suggest_parts(bpy.types.Operator):
    bl_idname = SUGGEST_PARTS_ID
    bl_label = "Suggest Parts"
    bl_description = "Let the AI list the parts it sees; edit or remove them afterwards"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    node_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return state.session is not None and state.job is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        card = find_card(context.blend_data, self.tree_name, self.node_name, WF_CreateNodeParts)
        if card is None:
            self.report({"ERROR"}, "Pick a Parts card on the Create 3D canvas first.")
            return {"CANCELLED"}
        try:
            path = image_source(wired_image(card))
            profile = Profile(context.window_manager.wf_create.profile)
            token = uuid.uuid4().hex
            run, note = state.start_suggest(path, profile, token)
        except (RuntimeError, ValueError, OSError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        card.run_token = token
        card.error = ""
        pending = _Pending(token, card.id_data.name, card.name, run)
        completion.watch(functools.partial(finish_suggest, pending))
        if note is not None:
            self.report({"WARNING"}, note)
        self.report({"INFO"}, f"Looking for parts in {path.name}")
        return {"FINISHED"}


classes = (WF_CREATE_OT_suggest_parts,)
