# Generate on the Texture card: export the newest mesh of the wired 3D card, let the worker paint
# it on the engine, and when the job ends swap in the unwrapped mesh and build its material.
import functools
import random
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path

import bpy
from bpy.props import StringProperty
from mathutils import Vector

from .. import completion, state
from ..canvas.cards import (
    GENERATE_TEXTURE_ID,
    WF_CreateNodeImage,
    WF_CreateNodeMesh,
    WF_CreateNodeTexture,
    card_mesh,
    image_source,
    texture_blocked,
)
from ..canvas.tree import find_card
from ..core import contract
from ..core.graphs import SEED_LIMIT
from ..core.profiles import Profile
from ..core.texture_graph import MapKind, TextureRequest
from ..runtime.jobs import JobState, Outcome
from ..services.importer import discard_collections, discard_imported
from ..services.texture import (
    build_material,
    discard_copy,
    earlier_maps,
    export_copy,
    mesh_fingerprint,
    store_maps,
    swap_mesh,
)
from .generate import import_glb

_PAINTED = frozenset({MapKind.COLOR, MapKind.METAL, MapKind.ROUGHNESS})


@dataclass(frozen=True)
class _Pending:
    token: str
    tree: str
    node: str
    scene: str
    target: str
    centre: tuple[float, float, float]
    fingerprint: str
    run: state.TextureRun


def _upstream_image(card: bpy.types.Node) -> Path:
    links = card.inputs[0].links if card.inputs else ()
    mesh = links[0].from_node if links else None
    image_links = mesh.inputs[0].links if isinstance(mesh, WF_CreateNodeMesh) else ()
    image = image_links[0].from_node if image_links else None
    if not isinstance(image, WF_CreateNodeImage):
        raise ValueError("The mesh has no source image; wire an Image card before the 3D card.")
    return image_source(image)


def _painting_image(obj: bpy.types.Object, card: bpy.types.Node) -> Path:
    source = obj.get(contract.SOURCE_IMAGE_KEY)
    if isinstance(source, str) and source and Path(bpy.path.abspath(source)).is_file():
        return Path(bpy.path.abspath(source))
    return _upstream_image(card)


def export_mesh(
    context: bpy.types.Context, obj: bpy.types.Object, path: Path
) -> tuple[float, float, float]:
    # The glTF exporter exists only as an operator; it works on the selection, which is restored.
    copy, centre = export_copy(obj, context.scene)
    view_layer = context.view_layer
    selected = list(context.selected_objects)
    active = view_layer.objects.active
    try:
        for item in selected:
            item.select_set(False)
        copy.select_set(True)
        view_layer.objects.active = copy
        path.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.export_scene.gltf(
            filepath=str(path),
            use_selection=True,
            export_format="GLB",
            export_materials="NONE",
            export_yup=True,
            export_texcoords=True,
            export_normals=True,
            export_animations=False,
            export_skins=False,
            export_morph=False,
            export_apply=False,
        )
    finally:
        discard_copy(copy)
        for item in selected:
            if item.name in view_layer.objects:
                item.select_set(True)
        view_layer.objects.active = active
    return tuple(centre)


def _unwrapped_mesh(
    context: bpy.types.Context, glb: Path, scene: bpy.types.Scene
) -> bpy.types.Mesh:
    collections = set(context.blend_data.collections)
    try:
        # glTF splits vertices at UV seams; merging keeps the painted mesh closed.
        objects = import_glb(context, glb, scene, merge_vertices=True)
    finally:
        discard_collections(
            [item for item in context.blend_data.collections if item not in collections]
        )
    try:
        meshes = [item for item in objects if item.type == "MESH"]
        if len(meshes) != 1:
            raise RuntimeError("The engine's unwrapped mesh file has no single mesh in it.")
        unwrapped = meshes[0].data.copy()
        unwrapped.transform(meshes[0].matrix_world)
    finally:
        discard_imported(objects)
    return unwrapped


def _apply(context: bpy.types.Context, obj: bpy.types.Object, pending: _Pending) -> None:
    result = pending.run.result
    if result is None:
        raise RuntimeError("The engine finished without a result.")
    if obj.mode != "OBJECT":
        raise RuntimeError(f"{obj.name} was in Edit Mode; leave it and generate again.")
    if mesh_fingerprint(obj.data) != pending.fingerprint:
        raise RuntimeError(f"{obj.name} changed while it was painted; generate again.")
    unwrapped = None
    if result.glb is not None:
        scene = context.blend_data.scenes.get(pending.scene) or context.scene
        unwrapped = _unwrapped_mesh(context, result.glb, scene)
    try:
        images = store_maps(result.maps, obj, context.blend_data.filepath)
    except OSError:
        if unwrapped is not None:
            bpy.data.meshes.remove(unwrapped)
        raise
    if unwrapped is None:
        images = earlier_maps(obj, frozenset(images)) | images
    else:
        swap_mesh(obj, unwrapped, Vector(pending.centre))
    build_material(obj, images)


def finish_texture(pending: _Pending, finished: JobState) -> None:
    context = bpy.context
    card = find_card(context.blend_data, pending.tree, pending.node, WF_CreateNodeTexture)
    # Another file may hold a card with the same names; only the card that started the run counts.
    if card is None or card.run_token != pending.token:
        return
    card.run_token = ""
    try:
        card.error = _outcome(context, pending, finished)
    finally:
        # The run folder holds the exported mesh and the engine's maps, copied or packed by now.
        shutil.rmtree(state.export_folder(pending.token), ignore_errors=True)


def _outcome(context: bpy.types.Context, pending: _Pending, finished: JobState) -> str:
    if finished.outcome is Outcome.CANCELLED:
        return ""
    if finished.outcome is not Outcome.DONE:
        return finished.error or "The texture failed without saying why."
    obj = context.blend_data.objects.get(pending.target)
    if obj is None or obj.type != "MESH":
        return f"{pending.target} is gone; nothing was painted."
    try:
        _apply(context, obj, pending)
    except (RuntimeError, ValueError, OSError) as error:
        return str(error)
    if bpy.ops.ed.undo_push.poll():
        bpy.ops.ed.undo_push(message=f"Texture {obj.name}")
    return ""


class WF_CREATE_OT_generate_texture(bpy.types.Operator):
    bl_idname = GENERATE_TEXTURE_ID
    bl_label = "Generate"
    bl_description = (
        "Paint the newest mesh of the wired 3D card with the ticked maps on the local engine"
    )
    bl_options = {"REGISTER", "UNDO"}

    tree_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    node_name: StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return state.session is not None and state.job is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        card = find_card(context.blend_data, self.tree_name, self.node_name, WF_CreateNodeTexture)
        if card is None:
            self.report({"ERROR"}, "Pick a Texture card on the Create 3D canvas first.")
            return {"CANCELLED"}
        mesh_file = None
        try:
            reason = texture_blocked(context, card)
            if reason is not None:
                raise ValueError(reason)
            maps = card.maps()
            obj = card_mesh(card)
            image = _painting_image(obj, card) if maps & _PAINTED else None
            profile = Profile(context.window_manager.wf_create.profile)
            token = uuid.uuid4().hex
            request = TextureRequest(
                maps=maps,
                size=int(card.size),
                seed=random.randrange(SEED_LIMIT),
                prefix=f"wf_create/{token}/",
                unwrap=not obj.data.uv_layers,
            )
            if state.job_running():
                raise RuntimeError("Another engine task is already running.")
            mesh_file = state.export_folder(token) / f"{token}.glb"
            fingerprint = mesh_fingerprint(obj.data)
            centre = export_mesh(context, obj, mesh_file)
            run, note = state.start_texture(request, mesh_file, image, profile, token)
        except (RuntimeError, ValueError, OSError) as error:
            if mesh_file is not None:
                shutil.rmtree(mesh_file.parent, ignore_errors=True)
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        card.run_token = token
        card.error = ""
        pending = _Pending(
            token,
            card.id_data.name,
            card.name,
            context.scene.name,
            obj.name,
            centre,
            fingerprint,
            run,
        )
        completion.watch(functools.partial(finish_texture, pending))
        if note is not None:
            self.report({"WARNING"}, note)
        self.report({"INFO"}, f"Painting {obj.name}")
        return {"FINISHED"}
