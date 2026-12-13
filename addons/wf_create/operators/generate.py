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
    WF_CreateNodeImage,
    WF_CreateNodeMesh,
    image_source,
)
from ..canvas.tree import find_card
from ..core.graphs import SEED_LIMIT, MeshRequest
from ..core.profiles import Profile
from ..runtime.jobs import JobState, Outcome
from ..services.importer import (
    MeshPlacement,
    discard_collections,
    discard_imported,
    place_mesh,
)
from ..services.transparency import has_transparency


@dataclass(frozen=True)
class _Pending:
    token: str
    tree: str
    node: str
    scene: str
    placement: MeshPlacement
    run: state.GenerationRun


def import_glb(
    context: bpy.types.Context, path: Path, scene: bpy.types.Scene, *, merge_vertices: bool = False
) -> list[bpy.types.Object]:
    # The glTF importer exists only as an operator; it is the one bpy.ops call of the stage.
    before = set(context.blend_data.objects)
    window = next((item for item in context.window_manager.windows if item.scene == scene), None)
    view_layer = window.view_layer if window is not None else scene.view_layers[0]
    override = {"scene": scene, "view_layer": view_layer, "collection": scene.collection}
    if window is not None:
        override["window"] = window
    try:
        with context.temp_override(**override):
            bpy.ops.import_scene.gltf(
                filepath=str(path),
                import_scene_as_collection=False,
                merge_vertices=merge_vertices,
            )
    except RuntimeError as error:
        discard_imported([obj for obj in context.blend_data.objects if obj not in before])
        raise RuntimeError(f"Could not import the engine's mesh {path.name}: {error}") from error
    return [obj for obj in context.blend_data.objects if obj not in before]


def _image_card(card: bpy.types.Node) -> bpy.types.Node:
    links = card.inputs[0].links if card.inputs else ()
    image = links[0].from_node if links else None
    if not isinstance(image, WF_CreateNodeImage):
        raise ValueError("Connect an Image card to the 3D card.")
    return image


def _removes_background(image: bpy.types.Node, path: Path) -> bool:
    # A missing file is reported by the engine checks with a clearer message.
    if not image.remove_background or not path.is_file():
        return image.remove_background
    return not has_transparency(path)


def _placement(context: bpy.types.Context, card: bpy.types.Node, path: Path) -> MeshPlacement:
    x, y, _ = context.scene.cursor.location
    return MeshPlacement(path, card.target_height, (x, y, 0.0))


def _import_mesh(
    context: bpy.types.Context, card: bpy.types.Node, scene: bpy.types.Scene, pending: _Pending
) -> bpy.types.Object:
    result = pending.run.result
    if result is None:
        raise RuntimeError("The engine finished without a result.")
    collections = set(context.blend_data.collections)
    try:
        objects = import_glb(context, result.glb, scene)
    finally:
        # Only what the importer made goes; the stage collection is created afterwards.
        discard_collections(
            [item for item in context.blend_data.collections if item not in collections]
        )
    return place_mesh(objects, card, scene, pending.placement)


def finish_generation(pending: _Pending, finished: JobState) -> None:
    context = bpy.context
    card = find_card(context.blend_data, pending.tree, pending.node, WF_CreateNodeMesh)
    # Another file may hold a card with the same names; only the card that started the run counts.
    if card is None or card.run_token != pending.token:
        return
    card.run_token = ""
    if finished.outcome is Outcome.CANCELLED:
        return
    if finished.outcome is not Outcome.DONE:
        card.error = finished.error or "The generation failed without saying why."
        return
    scene = context.blend_data.scenes.get(pending.scene) or context.scene
    try:
        generated = _import_mesh(context, card, scene, pending)
    except (RuntimeError, ValueError, OSError) as error:
        card.error = str(error)
        return
    card.last_mesh = generated
    if bpy.ops.ed.undo_push.poll():
        bpy.ops.ed.undo_push(message=f"Generate {generated.name}")


class WF_CREATE_OT_generate(bpy.types.Operator):
    bl_idname = GENERATE_ID
    bl_label = "Generate"
    bl_description = "Turn the connected image into a new mesh on the local engine"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    node_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return state.session is not None and state.job is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        card = find_card(context.blend_data, self.tree_name, self.node_name, WF_CreateNodeMesh)
        if card is None:
            self.report({"ERROR"}, "Pick a 3D card on the Create 3D canvas first.")
            return {"CANCELLED"}
        try:
            image = _image_card(card)
            path = image_source(image)
            profile = Profile(context.window_manager.wf_create.profile)
            token = uuid.uuid4().hex
            request = MeshRequest(
                remove_background=_removes_background(image, path),
                final_faces=card.final_faces,
                seed=random.randrange(SEED_LIMIT),
                prefix=f"wf_create/{token}/",
                profile=profile,
            )
            run, note = state.start_generation(request, path, profile, token)
        except (RuntimeError, ValueError, OSError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        card.run_token = token
        card.error = ""
        placement = _placement(context, card, path)
        pending = _Pending(token, card.id_data.name, card.name, context.scene.name, placement, run)
        completion.watch(functools.partial(finish_generation, pending))
        if note is not None:
            self.report({"WARNING"}, note)
        self.report({"INFO"}, f"Generating a 3D model from {path.name}")
        return {"FINISHED"}
