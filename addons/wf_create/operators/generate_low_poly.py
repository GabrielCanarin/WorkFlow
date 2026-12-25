# Generate on the Retopology card: turn the mesh of the wired 3D card into quads, as the card asks.
import functools
import uuid

import bpy
from bpy.props import StringProperty

from .. import completion, state
from ..canvas.cards import (
    GENERATE_LOW_POLY_ID,
    WF_CreateNodeRetopology,
    card_mesh,
    retopology_blocked,
)
from ..canvas.tree import find_card, mark_stage
from ..core.flow import Stage
from ..runtime.jobs import JobState, Outcome
from .quads import Pending, finish_quads, start_quads


def _finish(token: str, tree: str, node: str, pending: Pending, finished: JobState) -> None:
    card = find_card(bpy.context.blend_data, tree, node, WF_CreateNodeRetopology)
    # Another file may hold a card with the same names; only the card that started the run counts.
    if card is None or card.run_token != token:
        return
    card.run_token = ""
    if finished.outcome is Outcome.FAILED:
        card.error = finished.error or "The retopology failed without saying why."
    finish_quads(pending, finished)


class WF_CREATE_OT_generate_low_poly(bpy.types.Operator):
    bl_idname = GENERATE_LOW_POLY_ID
    bl_label = "Generate"
    bl_description = (
        "Make a clean mesh of quads from the mesh of the wired 3D card, which is only hidden. "
        "Generating again replaces the last result"
    )
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    node_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return state.job is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        card = find_card(
            context.blend_data, self.tree_name, self.node_name, WF_CreateNodeRetopology
        )
        if card is None:
            self.report({"ERROR"}, "Pick a Retopology card on the Create 3D canvas first.")
            return {"CANCELLED"}
        token = f"{state.RETOPOLOGY}-{uuid.uuid4().hex}"
        try:
            reason = retopology_blocked(card)
            if reason is not None:
                raise ValueError(reason)
            if state.job_running():
                raise RuntimeError("Another task is already running.")
            source, depsgraph = card_mesh(card), context.evaluated_depsgraph_get()
            pending = start_quads(source, depsgraph, choices=card.low_poly, tag=token)
        except (RuntimeError, ValueError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        card.run_token = token
        card.error = ""
        mark_stage(card.id_data, Stage.RETOPOLOGY)
        completion.watch(functools.partial(_finish, token, card.id_data.name, card.name, pending))
        self.report({"INFO"}, f"Generating the low poly of {source.name}")
        return {"FINISHED"}
