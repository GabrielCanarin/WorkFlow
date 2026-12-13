# The refiner step after Pixal3D: the judge's verdict and the ComfyUI graph that refines the clean
# mesh with Hi3D (organic shapes) or Direct3D (hard shapes), capped at a million faces.
from dataclasses import dataclass
from enum import StrEnum

from .graphs import GraphBuilder, Link, MeshRequest, subject_mask, uses_judge
from .profiles import Profile

REFINED_FACE_CAP = 1_000_000
_HI3D_STEPS = 25
_DIRECT3D_STEPS = 8
_HI3D_AXES = "Y-up (glTF, Trellis2, Pixal3D, Load 3D)"
_HI3D_TRANSFORMER = "hi3d\\transformer_{}\\model.safetensors"
_DIRECT3D_MODEL = "direct3d_v3_1.1_{}_int8_convrot.safetensors"


class Refiner(StrEnum):
    HI3D = "hi3d"
    DIRECT3D = "direct3d"

    @property
    def label(self) -> str:
        return {Refiner.HI3D: "Hi3D", Refiner.DIRECT3D: "Direct3D"}[self]


@dataclass(frozen=True)
class RefineGraph:
    nodes: dict[str, dict]
    weights: dict[str, tuple[float, str]]
    mesh_node: str


def parse_verdict(text: str) -> Refiner:
    words = text.strip().upper().split()
    return Refiner.DIRECT3D if words and words[0].strip(".,!:") == "HARD" else Refiner.HI3D


def choose_refiner(profile: Profile, verdict: str | None) -> Refiner:
    if not uses_judge(profile) or verdict is None:
        return Refiner.HI3D
    return parse_verdict(verdict)


def refine_graph(request: MeshRequest, refiner: Refiner) -> RefineGraph:
    builder = GraphBuilder()
    # The run fills in the uploaded image and clean mesh before queueing the graph.
    image = builder.add("LoadImage", {"image": ""})
    mask = subject_mask(builder, image, request.remove_background)
    loaded = builder.add(
        "Load3DAdvanced", {"model_file": "", "viewport_state": {}, "width": 512, "height": 512}
    )
    mesh = builder.add("Get3DComponents", {"model_3d": [loaded, 0]})
    if refiner is Refiner.HI3D:
        refined = _hi3d(builder, [image, 0], mask, [mesh, 0], request)
    else:
        refined = _direct3d(builder, [image, 0], mask, [mesh, 0], request.seed)
    glb = builder.add(
        "SaveGLB",
        {"mesh": refined, "filename_prefix": f"{request.prefix}refined"},
        1,
        "Saving the mesh",
    )
    return RefineGraph(builder.nodes, builder.normalized_weights(), glb)


def _hi3d(builder: GraphBuilder, image: Link, mask: Link, mesh: Link, request: MeshRequest) -> Link:
    strong = request.profile is Profile.STRONG
    dtype = "fp8_e4m3fn" if strong else "default"
    dino = builder.add(
        "CLIPVisionLoader", {"clip_name": "dinov2-large\\model.safetensors"}, 1, "Loading the AI"
    )
    clip = builder.add(
        "CLIPVisionLoader",
        {"clip_name": "clip-vit-large-patch14\\model.safetensors"},
        1,
        "Loading the AI",
    )
    conditioning = builder.add(
        "Hi3DConditioning",
        {"dino_model": [dino, 0], "clip_model": [clip, 0], "image": image, "mask": mask},
        1,
        "Reading the image",
    )
    inputs: dict = {
        "transformer_512": [_hi3d_transformer(builder, 512, dtype), 0],
        "vae": [
            builder.add("Hi3DVAELoader", {"vae_name": "hi3d\\model.safetensors", "dtype": "fp32"}),
            0,
        ],
        "conditioning": [conditioning, 0],
        "mesh": mesh,
        "resolution": "1024" if strong else "512",
        "steps": _HI3D_STEPS,
        "seed": request.seed,
        "coarse_mesh_axes": _HI3D_AXES,
        "output_frame": "match input",
        "target_faces": REFINED_FACE_CAP,
        "remove_debris": 0.005,
        "scheduler": "heun",
    }
    if strong:
        inputs["transformer_1024"] = [_hi3d_transformer(builder, 1024, dtype), 0]
    refined = builder.add("Hi3DRefineMesh", inputs, 40 if strong else 20, "Refining the detail")
    return [refined, 0]


def _hi3d_transformer(builder: GraphBuilder, resolution: int, dtype: str) -> str:
    return builder.add(
        "Hi3DTransformerLoader",
        {"transformer_name": _HI3D_TRANSFORMER.format(resolution), "weight_dtype": dtype},
        2,
        "Loading the AI",
    )


def _direct3d(builder: GraphBuilder, image: Link, mask: Link, mesh: Link, seed: int) -> Link:
    dino = builder.add(
        "CLIPVisionLoader", {"clip_name": "dino_v3_vit_h_bf16.safetensors"}, 1, "Loading the AI"
    )
    stage = builder.add(
        "Direct3DV3Conditioning",
        {
            "clip_vision": [dino, 0],
            "resolution": "1024",
            "mesh": mesh,
            "front_image": image,
            "front_mask": mask,
        },
        1,
        "Reading the image",
    )
    coarse = _direct3d_sampler(builder, 1024, stage, seed, 8, "Refining the detail")
    upsample = builder.add(
        "Direct3DV3UpsampleStage",
        {"positive": [stage, 0], "samples": [coarse, 0], "resolution": "1536"},
    )
    fine = _direct3d_sampler(builder, 1536, upsample, seed, 10, "Refining the fine detail")
    decoded = builder.add("Direct3DV3Decode", {"samples": [fine, 0]}, 4, "Building the mesh")
    decimated = builder.add(
        "DecimateMesh",
        {
            "mesh": [decoded, 0],
            "target_face_count": REFINED_FACE_CAP,
            "placement_mode": "midpoint",
        },
        6,
        "Simplifying the mesh",
    )
    return [decimated, 0]


def _direct3d_sampler(  # noqa: PLR0913, PLR0917 - one sampler stage of the cascade
    builder: GraphBuilder, resolution: int, stage: str, seed: int, weight: float, message: str
) -> str:
    model = builder.add(
        "UNETLoader",
        {"unet_name": _DIRECT3D_MODEL.format(resolution), "weight_dtype": "default"},
        2,
        "Loading the AI",
    )
    return builder.add(
        "KSampler",
        {
            "model": [model, 0],
            "seed": seed,
            "steps": _DIRECT3D_STEPS,
            "cfg": 4.0,
            "sampler_name": "euler",
            "scheduler": "simple",
            "positive": [stage, 0],
            "negative": [stage, 1],
            "latent_image": [stage, 2],
            "denoise": 1.0,
        },
        weight,
        message,
    )
