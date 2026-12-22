# The refine step after Pixal3D: the ComfyUI graph that refines the clean mesh with Hi3D, capped
# at a million faces, and the checks on what refining did to it.
from dataclasses import dataclass

from .graphs import (
    REFINED_FACE_CAP,
    GraphBuilder,
    Link,
    MeshRequest,
    close_mesh,
    decimate_mesh,
    save_mesh,
    subject_mask,
)
from .profiles import Profile

_HI3D_STEPS = 25
_HI3D_AXES = "Y-up (glTF, Trellis2, Pixal3D, Load 3D)"


@dataclass(frozen=True)
class RefineGraph:
    nodes: dict[str, dict]
    weights: dict[str, tuple[float, str]]
    mesh_node: str


def refine_graph(request: MeshRequest, separator: str) -> RefineGraph:
    # ComfyUI names a model in a subfolder with the engine's path separator.
    builder = GraphBuilder()
    # The run fills in the uploaded image and clean mesh before queueing the graph.
    image = builder.add("LoadImage", {"image": ""})
    mask = subject_mask(builder, image, request.remove_background)
    loaded = builder.add(
        "Load3DAdvanced", {"model_file": "", "viewport_state": {}, "width": 512, "height": 512}
    )
    mesh = builder.add("Get3DComponents", {"model_3d": [loaded, 0]})
    refined, grid = _hi3d(builder, [image, 0], mask, [mesh, 0], request, separator)
    # Hi3D leaves small holes in thin parts; closing the result as a solid, as AZE did, brings a
    # refined dress near its unrefined tunnel count in about 2 s (real PC tests).
    closed = close_mesh(builder, refined, grid)
    decimated = decimate_mesh(builder, [closed, 0], REFINED_FACE_CAP)
    glb = save_mesh(builder, [decimated, 0], request.prefix, "refined")
    return RefineGraph(builder.nodes, builder.normalized_weights(), glb)


def _hi3d(  # noqa: PLR0913, PLR0917 - the refiner's inputs plus the engine's separator
    builder: GraphBuilder,
    image: Link,
    mask: Link,
    mesh: Link,
    request: MeshRequest,
    separator: str,
) -> tuple[Link, int]:
    # Hi3D at 1024 runs its 512 pass and then a 1024 one: about 2 minutes more than 512 alone,
    # for a dress whose lacing, seams and hems the 512 pass blurred (real PC tests).
    two_passes = request.profile is not Profile.LIGHT
    grid = 1024 if two_passes else 512
    dtype = "fp8_e4m3fn" if two_passes else "default"
    dino = _vision(builder, separator.join(("dinov2-large", "model.safetensors")))
    clip = _vision(builder, separator.join(("clip-vit-large-patch14", "model.safetensors")))
    vae = builder.add(
        "Hi3DVAELoader",
        {"vae_name": separator.join(("hi3d", "model.safetensors")), "dtype": "fp32"},
    )
    conditioning = builder.add(
        "Hi3DConditioning",
        {"dino_model": [dino, 0], "clip_model": [clip, 0], "image": image, "mask": mask},
        1,
        "Reading the image",
    )
    inputs: dict = {
        "transformer_512": [_hi3d_transformer(builder, 512, dtype, separator), 0],
        "vae": [vae, 0],
        "conditioning": [conditioning, 0],
        "mesh": mesh,
        "resolution": str(grid),
        "steps": _HI3D_STEPS,
        "seed": request.seed,
        "coarse_mesh_axes": _HI3D_AXES,
        "output_frame": "match input",
        "target_faces": REFINED_FACE_CAP,
        "remove_debris": 0.005,
        "scheduler": "heun",
    }
    if two_passes:
        inputs["transformer_1024"] = [_hi3d_transformer(builder, 1024, dtype, separator), 0]
    refined = builder.add("Hi3DRefineMesh", inputs, 40 if two_passes else 20, "Refining the detail")
    return [refined, 0], grid


def _vision(builder: GraphBuilder, name: str) -> str:
    return builder.add("CLIPVisionLoader", {"clip_name": name}, 1, "Loading the AI")


def _hi3d_transformer(builder: GraphBuilder, resolution: int, dtype: str, separator: str) -> str:
    name = separator.join(("hi3d", f"transformer_{resolution}", "model.safetensors"))
    return builder.add(
        "Hi3DTransformerLoader",
        {"transformer_name": name, "weight_dtype": dtype},
        2,
        "Loading the AI",
    )


# Hi3D at 512 turned a dress's thin skirt into lace: about 4,000 new tunnels against 125 in the
# unrefined mesh (real PC tests). Real detail such as a lantern's vents adds tens.
_TORN_MARGIN = 500
_TORN_FACTOR = 3


def tore(before: int, after: int) -> bool:
    # Whether refining punched holes through the mesh, from its tunnel counts before and after.
    return after > max(before * _TORN_FACTOR, before + _TORN_MARGIN)


# Hi3D closes every opening it leaves with a flat fan and refines the fan in its next pass: a
# dress came back with a plate across its open front and another under its hem, and a hat closed
# under its brim, on every seed and whichever image brightness (real PC tests). Farther than 3% of
# their object's size from the unrefined mesh lay 4% to 10% of those dresses and that hat, against
# at most 0.01% of a refined body, head, hair, boots and staff. Keeping the unrefined dress
# instead left it looking melted; taking the plates off keeps the refined folds and lacing. On
# one seed the plates also hid where Hi3D had torn the skirt, so the unrefined surface fills
# what the refined mesh lost.
COVER_DISTANCE = 0.03
_COVER_SHARE = 0.01


def capped(share: float) -> bool:
    # Whether refining laid new surface over the mesh's openings, from the share of the refined
    # surface farther than COVER_DISTANCE of the object's size from the unrefined one.
    return share > _COVER_SHARE
