# The second half of the Texture card when a Retopology card is before it: what was painted on the
# high poly is copied to the low one, in a background Blender.
import functools
import shutil
from dataclasses import dataclass

import bpy

from .. import completion, state
from ..canvas.cards import WF_CreateNodeTexture, card_mesh, low_polys
from ..canvas.tree import find_card
from ..runtime.jobs import JobState, Outcome
from ..runtime.texture_copy import CopiedMaps
from ..services.texture import apply_copy, fingerprint_of, write_pair


@dataclass(frozen=True)
class _Pending:
    token: str
    tree: str
    node: str
    # Generating the low poly again replaces it; the session ids stay with the objects.
    lows: tuple[int, ...]
    fingerprint: str
    run: state.Run[CopiedMaps]


def start_copy(card: WF_CreateNodeTexture, token: str) -> None:
    high, lows = card_mesh(card), low_polys(card)
    folder = state.export_folder(token)
    folder.mkdir(parents=True, exist_ok=True)
    try:
        blend = folder / "meshes.blend"
        write_pair(high, lows, blend)
        run = state.start_texture_copy(blend, int(card.size), token)
    except (RuntimeError, OSError):
        shutil.rmtree(folder, ignore_errors=True)
        raise
    card.run_token = token
    pending = _Pending(
        token,
        card.id_data.name,
        card.name,
        tuple(low.session_uid for low in lows),
        fingerprint_of(lows),
        run,
    )
    completion.watch(functools.partial(_finish, pending))


def _finish(pending: _Pending, finished: JobState) -> None:
    data = bpy.context.blend_data
    card = find_card(data, pending.tree, pending.node, WF_CreateNodeTexture)
    # Another file may hold a card with the same names; only the card that started the run counts.
    if card is None or card.run_token != pending.token:
        return
    card.run_token = ""
    try:
        card.error = _outcome(data, pending, finished)
    finally:
        shutil.rmtree(state.export_folder(pending.token), ignore_errors=True)


def _outcome(data: bpy.types.BlendData, pending: _Pending, finished: JobState) -> str:
    if finished.outcome is Outcome.CANCELLED:
        return ""
    if finished.outcome is not Outcome.DONE:
        return finished.error or "Copying to the low poly failed without saying why."
    found = {obj.session_uid: obj for obj in data.objects if obj.session_uid in pending.lows}
    if len(found) < len(pending.lows):
        return "The low poly is gone; generate again."
    lows, copied = [found[uid] for uid in pending.lows], pending.run.result
    try:
        apply_copy(lows, copied.maps, copied.places, pending.fingerprint, data.filepath)
    except (RuntimeError, OSError) as error:
        return str(error)
    if bpy.ops.ed.undo_push.poll():
        bpy.ops.ed.undo_push(message=f"Texture {lows[0].name}")
    return ""
