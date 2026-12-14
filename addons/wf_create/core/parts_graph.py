# ComfyUI API graphs of the Parts card: the vision model suggests the parts, then SAM3 finds each
# part (by name or by the user's points) and FLUX.2 Klein redraws it whole on white (Faithful mode).
import json
import re
from dataclasses import dataclass

from .graphs import JUDGE_MODEL, GraphBuilder, Link

MAX_VARIATIONS = 8
MAX_SUGGESTED = 8
PART_SIZE = 1024
_MAX_NAME_LENGTH = 40
_SAM = "sam3.1_multiplex_fp16.safetensors"
_UNET = "flux-2-klein-base-9b_int8_convrot.safetensors"
_DISTILL = "flux-2-klein-9b_distill_lora_avg_rank_345_bf16.safetensors"
_TEXT_ENCODER = "qwen_3_8b_fp8mixed.safetensors"
_VAE = "ultratex_flux2_vae_fp32.safetensors"
_STEPS = 4
_THRESHOLD = 0.4
# Refinement passes clean a text match but scatter specks around a point match (real PC tests).
_TEXT_REFINE_PASSES = 2
_POINT_REFINE_PASSES = 0
SUGGEST_PROMPT = (
    "List the separate parts of the main subject in this image that a 3D artist would model as "
    "their own pieces (for example clothing items, accessories, held props, wheels, glass, "
    "handles). Do not list body parts or the whole subject. Answer with one short English name "
    f"per line, at most {MAX_SUGGESTED} lines, no numbering, no extra words."
)
_LIST_MARK = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")
_NOT_SLUG = re.compile(r"[^a-z0-9]+")

type Point = tuple[int, int]


@dataclass(frozen=True)
class PartSpec:
    name: str
    points: tuple[Point, ...] = ()


@dataclass(frozen=True)
class PartsRequest:
    parts: tuple[PartSpec, ...]
    variations: int
    seed: int
    prefix: str

    def __post_init__(self) -> None:
        if not self.parts:
            raise ValueError("Pick at least one part to generate.")
        if any(not part.name.strip() for part in self.parts):
            raise ValueError("Every part needs a name.")
        if not 1 <= self.variations <= MAX_VARIATIONS:
            raise ValueError(f"Variations must be 1 to {MAX_VARIATIONS}, got {self.variations}.")


@dataclass(frozen=True)
class PartsGraph:
    nodes: dict[str, dict]
    weights: dict[str, tuple[float, str]]
    part_nodes: tuple[str, ...]


@dataclass(frozen=True)
class SuggestGraph:
    nodes: dict[str, dict]
    weights: dict[str, tuple[float, str]]
    text_node: str


def part_slug(name: str) -> str:
    # File names of a part's images, so the meshes made from them are named after the part.
    return _NOT_SLUG.sub("_", name.lower()).strip("_") or "part"


def part_prompt(name: str) -> str:
    return (
        f"Show only the {name.strip()} from the reference image by itself, whole and complete, "
        "centered on a plain white background. Keep its exact shape, colors, materials and "
        "details. Fill in any part that was hidden or cut off. No person, no body, no other "
        "objects."
    )


def suggest_graph() -> SuggestGraph:
    builder = GraphBuilder()
    # The engine names the uploaded image; the run fills it in before queueing the graph.
    image = builder.add("LoadImage", {"image": ""})
    scaled = builder.add(
        "ImageScaleToTotalPixels",
        {"image": [image, 0], "upscale_method": "area", "megapixels": 1.0, "resolution_steps": 1},
    )
    model = builder.add(
        "CLIPLoader",
        {"clip_name": JUDGE_MODEL, "type": "stable_diffusion"},
        2,
        "Loading the AI",
    )
    answer = builder.add(
        "TextGenerate",
        {
            "clip": [model, 0],
            "prompt": SUGGEST_PROMPT,
            "max_length": 96,
            "sampling_mode": "off",
            "image": [scaled, 0],
        },
        3,
        "Looking for parts",
    )
    text = builder.add("PreviewAny", {"source": [answer, 0]})
    return SuggestGraph(builder.nodes, builder.normalized_weights(), text)


def parse_parts(text: str | None) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for line in (text or "").splitlines():
        name = _LIST_MARK.sub("", line).strip().strip(".,;:").strip()
        if not name or len(name) >= _MAX_NAME_LENGTH or name.lower() in seen:
            continue
        seen.add(name.lower())
        names.append(name)
    return names[:MAX_SUGGESTED]


def parts_graph(request: PartsRequest) -> PartsGraph:
    builder = GraphBuilder()
    # The engine names the uploaded image; the run fills it in before queueing the graph.
    image = builder.add("LoadImage", {"image": ""})
    sam = builder.add("CheckpointLoaderSimple", {"ckpt_name": _SAM}, 1, "Loading the AI")
    crops = [_crop(builder, [image, 0], sam, part) for part in request.parts]

    unet = builder.add(
        "UNETLoader", {"unet_name": _UNET, "weight_dtype": "default"}, 2, "Loading the AI"
    )
    model = builder.add(
        "LoraLoaderModelOnly",
        {"model": [unet, 0], "lora_name": _DISTILL, "strength_model": 1.0},
    )
    encoder = builder.add(
        "CLIPLoader", {"clip_name": _TEXT_ENCODER, "type": "flux2"}, 1, "Loading the AI"
    )
    vae = builder.add("VAELoader", {"vae_name": _VAE})
    saved = tuple(
        _redraw(builder, request, index, crop, (model, encoder, vae))
        for index, crop in enumerate(crops)
    )
    return PartsGraph(builder.nodes, builder.normalized_weights(), saved)


def _crop(builder: GraphBuilder, image: Link, sam: str, part: PartSpec) -> str:
    detect = {
        "model": [sam, 0],
        "image": image,
        "threshold": _THRESHOLD,
        "individual_masks": False,
    }
    if part.points:
        detect["positive_coords"] = json.dumps([{"x": x, "y": y} for x, y in part.points])
        detect["refine_iterations"] = _POINT_REFINE_PASSES
    else:
        text = builder.add("CLIPTextEncode", {"text": part.name.strip(), "clip": [sam, 1]})
        detect["conditioning"] = [text, 0]
        detect["refine_iterations"] = _TEXT_REFINE_PASSES
    mask = builder.add("SAM3_Detect", detect, 1, f"Finding the {part.name.strip()}")
    return builder.add(
        "ImageCropToMask",
        {
            "images": image,
            "masks": [mask, 0],
            "width": PART_SIZE,
            "height": PART_SIZE,
            "pad_factor": 1.15,
            "grow_mask": 2,
            "background": "#ffffff",
        },
    )


def _redraw(
    builder: GraphBuilder,
    request: PartsRequest,
    index: int,
    crop: str,
    models: tuple[str, str, str],
) -> str:
    model, encoder, vae = models
    part = request.parts[index]
    prompt = builder.add("CLIPTextEncode", {"text": part_prompt(part.name), "clip": [encoder, 0]})
    reference = builder.add("VAEEncode", {"pixels": [crop, 0], "vae": [vae, 0]})
    positive = builder.add(
        "ReferenceLatent", {"conditioning": [prompt, 0], "latent": [reference, 0]}
    )
    negative = builder.add("ConditioningZeroOut", {"conditioning": [prompt, 0]})
    empty = builder.add(
        "EmptyFlux2LatentImage",
        {"width": PART_SIZE, "height": PART_SIZE, "batch_size": request.variations},
    )
    sampled = builder.add(
        "KSampler",
        {
            "model": [model, 0],
            "positive": [positive, 0],
            "negative": [negative, 0],
            "latent_image": [empty, 0],
            "seed": request.seed + index,
            "steps": _STEPS,
            "cfg": 1.0,
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": 1.0,
        },
        2 + request.variations,
        f"Drawing the {part.name.strip()}",
    )
    decoded = builder.add("VAEDecode", {"samples": [sampled, 0], "vae": [vae, 0]})
    return builder.add(
        "SaveImage",
        {"images": [decoded, 0], "filename_prefix": f"{request.prefix}{part_slug(part.name)}"},
    )
