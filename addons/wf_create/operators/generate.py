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
from ..core.scale import subject_fraction, subject_height
from ..runtime.jobs import JobState, Outcome
from ..services.importer import (
    VersionPlacement,
    discard_collections,
    discard_imported,
    place_version,
)
from ..services.subject import has_transparency, subject_rows


@dataclass(frozen=True)
class _Source:
    path: Path
    reference: str | None
    reference_height: float | None
    typed_height: float


@dataclass(frozen=True)
class _Pending:
    token: str
    tree: str
    node: str
    scene: str
    source: _Source
    run: state.GenerationRun


def import_glb(
    context: bpy.types.Context, path: Path, scene: bpy.types.Scene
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
            bpy.ops.import_scene.gltf(filepath=str(path), import_scene_as_collection=False)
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


def _source(image: bpy.types.Node) -> _Source:
    path, reference_height, typed = image_source(image)
    reference = image.reference.name if reference_height is not None else None
    return _Source(path, reference, reference_height, typed)


def _removes_background(image: bpy.types.Node, path: Path) -> bool:
    # A missing file is reported by the engine checks with a clearer message.
    if not image.remove_background or not path.is_file():
        return image.remove_background
    return not has_transparency(path)


def _location(scene: bpy.types.Scene, reference: str | None) -> tuple[float, float, float]:
    obj = bpy.data.objects.get(reference) if reference else None
    if obj is None:
        return tuple(scene.cursor.location)
    x, y, _ = obj.matrix_world.translation
    return x, y, 0.0


def _target_height(source: _Source, mask: Path) -> float:
    if source.reference_height is None:
        return subject_height(None, 1.0, source.typed_height)
    fraction = subject_fraction(*subject_rows(mask))
    return subject_height(source.reference_height, fraction, source.typed_height)


def _import_version(
    context: bpy.types.Context, card: bpy.types.Node, scene: bpy.types.Scene, pending: _Pending
) -> bpy.types.Object:
    result = pending.run.result
    if result is None:
        raise RuntimeError("The engine finished without a result.")
    source = pending.source
    placement = VersionPlacement(
        source.path, _target_height(source, result.mask), _location(scene, source.reference)
    )
    collections = set(context.blend_data.collections)
    try:
        objects = import_glb(context, result.glb, scene)
    finally:
        # Only what the importer made goes; the stage collection is created afterwards.
        discard_collections(
            [item for item in context.blend_data.collections if item not in collections]
        )
    return place_version(objects, card, scene, placement)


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
        version = _import_version(context, card, scene, pending)
    except (RuntimeError, ValueError, OSError) as error:
        card.error = str(error)
        return
    if bpy.ops.ed.undo_push.poll():
        bpy.ops.ed.undo_push(message=f"Generate {version.name}")


class WF_CREATE_OT_generate(bpy.types.Operator):
    bl_idname = GENERATE_ID
    bl_label = "Generate"
    bl_description = "Turn the connected image into a new 3D version on the local engine"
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
            source = _source(image)
            profile = Profile(context.window_manager.wf_create.profile)
            token = uuid.uuid4().hex
            request = MeshRequest(
                image=source.path.name,
                remove_background=_removes_background(image, source.path),
                final_faces=card.final_faces,
                seed=random.randrange(SEED_LIMIT),
                prefix=f"wf_create/{token}/",
                profile=profile,
            )
            run, note = state.start_generation(request, source.path, profile, token)
        except (RuntimeError, ValueError, OSError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        card.run_token = token
        card.error = ""
        pending = _Pending(token, card.id_data.name, card.name, context.scene.name, source, run)
        completion.watch(functools.partial(finish_generation, pending))
        if note is not None:
            self.report({"WARNING"}, note)
        self.report({"INFO"}, f"Generating a 3D model from {source.path.name}")
        return {"FINISHED"}
