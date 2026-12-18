# Generate on the 3D card: the worker runs the engine; when the job ends, the completion timer
# imports the GLB here on the main thread and hands the objects to the importer service.
import functools
import random
import uuid
from dataclasses import dataclass
from pathlib import Path

import bpy
from bpy.props import StringProperty

from .. import completion, state
from ..canvas.cards import (
    GENERATE_ID,
    WF_CreateNodeMesh,
    WF_CreateNodeViews,
    image_source,
    removes_background,
    wired_image,
)
from ..canvas.tree import find_card, mark_stage
from ..core.flow import Stage
from ..core.graphs import SEED_LIMIT, MeshRequest
from ..core.profiles import Profile
from ..core.refine import REFINER_KEY, tore
from ..core.sides import View, ordered
from ..runtime.generation import MeshResult
from ..runtime.jobs import JobState, Outcome
from ..services.importer import MeshPlacement, discard_imported, place_mesh
from ..services.mesh_data import tunnels
from ..services.transparency import has_transparency
from .gltf import import_glb


@dataclass(frozen=True)
class _Pending:
    token: str
    tree: str
    node: str
    scene: str
    placement: MeshPlacement


def _removes_background(image: bpy.types.Node, path: Path) -> bool:
    # A missing file is reported by the engine checks with a clearer message.
    wanted = removes_background(image)
    if not wanted or not path.is_file():
        return wanted
    return not has_transparency(path)


def _views(image: bpy.types.Node) -> tuple[tuple[View, ...], tuple[Path, ...]]:
    # The sides and their files in walking order, the pose first; one plain image has no sides.
    path = image_source(image)
    if not isinstance(image, WF_CreateNodeViews):
        return (), (path,)
    found = dict(image.ready_views())
    if not found:
        return (), (path,)
    found[View(image.reference)] = str(path)
    views = ordered(list(found))
    return views, tuple(Path(bpy.path.abspath(found[view])) for view in views)


def _placement(context: bpy.types.Context, card: bpy.types.Node, path: Path) -> MeshPlacement:
    x, y, _ = context.scene.cursor.location
    return MeshPlacement(path, card.target_height, (x, y, 0.0))


TORN_WARNING = "Refining with {} punched holes in this mesh, so it was kept unrefined."


def _import_mesh(
    context: bpy.types.Context,
    card: bpy.types.Node,
    scene: bpy.types.Scene,
    pending: _Pending,
    result: MeshResult | Exception | None,
) -> tuple[bpy.types.Object, str | None]:
    if result is None:
        raise RuntimeError("The engine finished without a result.")
    if isinstance(result, Exception):
        raise RuntimeError(str(result))
    objects = import_glb(context, result.glb, scene)
    warning, refiner = result.warning, result.refiner
    unrefined = _import_unrefined(context, result.unrefined, scene)
    if unrefined is not None:
        if tore(_tunnels(unrefined), _tunnels(objects)):
            discard_imported(objects)
            objects, warning, refiner = unrefined, TORN_WARNING.format(refiner.label), None
        else:
            discard_imported(unrefined)
    generated = place_mesh(objects, card, scene, pending.placement)
    if refiner is not None:
        generated[REFINER_KEY] = refiner.value
    return generated, warning


def _import_unrefined(
    context: bpy.types.Context, path: Path | None, scene: bpy.types.Scene
) -> list[bpy.types.Object] | None:
    # Only for the tear check: if it cannot be read, the refined mesh is kept unchecked.
    if path is None:
        return None
    try:
        return import_glb(context, path, scene)
    except RuntimeError:
        return None


def _tunnels(objects: list[bpy.types.Object]) -> int:
    return tunnels([obj.data for obj in objects if obj.type == "MESH"])


def finish_generations(
    pendings: list[_Pending], run: state.Run[list[MeshResult | Exception]], finished: JobState
) -> None:
    results = run.result or [None] * len(pendings)
    made = [
        name
        for pending, result in zip(pendings, results, strict=True)
        if (name := _finish_one(pending, result, finished)) is not None
    ]
    if made and bpy.ops.ed.undo_push.poll():
        bpy.ops.ed.undo_push(message=f"Generate {', '.join(made)}")


def _finish_one(
    pending: _Pending, result: MeshResult | Exception | None, finished: JobState
) -> str | None:
    context = bpy.context
    card = find_card(context.blend_data, pending.tree, pending.node, WF_CreateNodeMesh)
    # Another file may hold a card with the same names; only the card that started the run counts.
    if card is None or card.run_token != pending.token:
        return None
    card.run_token = ""
    if finished.outcome is Outcome.CANCELLED:
        return None
    if finished.outcome is not Outcome.DONE:
        card.error = finished.error or "The generation failed without saying why."
        return None
    scene = context.blend_data.scenes.get(pending.scene) or context.scene
    try:
        generated, warning = _import_mesh(context, card, scene, pending, result)
    except (RuntimeError, ValueError, OSError) as error:
        card.error = str(error)
        return None
    card.last_mesh = generated
    card.error = warning or ""
    return generated.name


def _order(context: bpy.types.Context, card: bpy.types.Node, token: str) -> state.MeshOrder:
    image = wired_image(card)
    views, paths = _views(image)
    request = MeshRequest(
        remove_background=_removes_background(image, paths[0]),
        final_faces=card.final_faces,
        seed=random.randrange(SEED_LIMIT),
        # The cards of a batch share the run's folder; the engine numbers their files.
        prefix=state.run_folder(token),
        profile=Profile(context.window_manager.wf_create.profile),
        refine=card.refine,
        views=views,
    )
    return state.MeshOrder(request, paths[0], paths[1:])


class WF_CREATE_OT_generate(bpy.types.Operator):
    bl_idname = GENERATE_ID
    bl_label = "Generate"
    bl_description = "Turn the connected image into a new mesh on the local engine"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    node_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    # Play runs every 3D card in one job, one card name per line, so each model loads once.
    batch: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return state.session is not None and state.job is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        names = self.batch.splitlines() or [self.node_name]
        cards = [
            find_card(context.blend_data, self.tree_name, name, WF_CreateNodeMesh) for name in names
        ]
        if any(card is None for card in cards):
            self.report({"ERROR"}, "Pick a 3D card on the Create 3D canvas first.")
            return {"CANCELLED"}
        token = uuid.uuid4().hex
        try:
            orders = [_order(context, card, token) for card in cards]
            profile = Profile(context.window_manager.wf_create.profile)
            run, note = state.start_generations(orders, profile, token)
        except (RuntimeError, ValueError, OSError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        pendings = []
        for card, order in zip(cards, orders, strict=True):
            card.run_token = token
            card.error = ""
            placement = _placement(context, card, order.image)
            pendings.append(
                _Pending(token, card.id_data.name, card.name, context.scene.name, placement)
            )
        mark_stage(cards[0].id_data, Stage.MESH)
        completion.watch(functools.partial(finish_generations, pendings, run))
        if note is not None:
            self.report({"WARNING"}, note)
        self.report({"INFO"}, f"Generating {len(cards)} 3D model(s)")
        return {"FINISHED"}
