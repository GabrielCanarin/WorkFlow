# ComfyUI API graphs of the Parts card: the vision model suggests the parts, then Qwen Image Edit
# draws each part alone from the subject cut out on white, every variation in one batch. Each
# part also saves a tiny copy of its raw drawing for the quick checks that decide what to redo.
import re
from dataclasses import dataclass

from .graphs import JUDGE_MODEL, GraphBuilder
from .part_prompts import (
    SUGGEST_PROMPT,
    Subject,
    cleanup_prompt,
    guess_subject,
    needs_cleanup,
    part_prompt,
    uses_base_body,
)

MAX_VARIATIONS = 8
PART_SIZE = 1024
CHECK_SIZE = 96
CHECK_FOLDER = "check/"
_UNET = "qwen_image_edit_2511_int8_convrot.safetensors"
_LIGHTNING = "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"
_TEXT_ENCODER = "qwen_2.5_vl_7b_fp8_scaled.safetensors"
_VAE = "qwen_image_vae.safetensors"
_BACKGROUND_MODEL = "birefnet.safetensors"
_STEPS = 4
_SHIFT = 3.1
# A little room around the subject, so the editor sees its whole outline.
_SUBJECT_PAD = 1.12
_PART_PAD = 1.1
_NOT_SLUG = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class PartsRequest:
    parts: tuple[str, ...]
    variations: int
    seed: int
    prefix: str
    # Every part on the card, so each prompt can name what to leave out.
    known: tuple[str, ...] = ()
    subject: Subject | None = None
    # How many images each part draws, when they differ (redoing only the failed ones).
    counts: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not self.parts:
            raise ValueError("Pick at least one part to generate.")
        if any(not part.strip() for part in self.parts):
            raise ValueError("Every part needs a name.")
        if not 1 <= self.variations <= MAX_VARIATIONS:
            raise ValueError(f"Variations must be 1 to {MAX_VARIATIONS}, got {self.variations}.")
        if self.counts and len(self.counts) != len(self.parts):
            raise ValueError(f"Got {len(self.counts)} counts for {len(self.parts)} parts.")
        if any(not 1 <= count <= MAX_VARIATIONS for count in self.counts):
            raise ValueError(f"Each count must be 1 to {MAX_VARIATIONS}, got {self.counts}.")

    @property
    def described(self) -> Subject:
        return self.subject or guess_subject(self.known or self.parts)

    def count(self, index: int) -> int:
        return self.counts[index] if self.counts else self.variations


@dataclass(frozen=True)
class PartsGraph:
    nodes: dict[str, dict]
    weights: dict[str, tuple[float, str]]
    image_node: str
    body_node: str | None
    part_nodes: tuple[str, ...]
    check_nodes: tuple[str, ...]


@dataclass(frozen=True)
class SuggestGraph:
    nodes: dict[str, dict]
    weights: dict[str, tuple[float, str]]
    text_node: str


def part_slug(name: str) -> str:
    # File names of a part's images, so the meshes made from them are named after the part.
    return _NOT_SLUG.sub("_", name.lower()).strip("_") or "part"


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
            "max_length": 128,
            "sampling_mode": "off",
            "image": [scaled, 0],
        },
        3,
        "Looking for parts",
    )
    text = builder.add("PreviewAny", {"source": [answer, 0]})
    return SuggestGraph(builder.nodes, builder.normalized_weights(), text)


@dataclass(frozen=True)
class _Shared:
    model: str
    encoder: str
    vae: str
    remover: str
    reference: str
    subject: str
    body: str | None


def parts_graph(request: PartsRequest) -> PartsGraph:
    builder = GraphBuilder()
    # The engine names the uploaded images; the run fills them in before queueing the graph.
    image = builder.add("LoadImage", {"image": ""})
    remover = builder.add("LoadBackgroundRemovalModel", {"bg_removal_name": _BACKGROUND_MODEL})
    subject = _cut_out(builder, [image, 0], remover, _SUBJECT_PAD)
    unet = builder.add(
        "UNETLoader", {"unet_name": _UNET, "weight_dtype": "default"}, 2, "Loading the AI"
    )
    fast = builder.add(
        "LoraLoaderModelOnly",
        {"model": [unet, 0], "lora_name": _LIGHTNING, "strength_model": 1.0},
    )
    shifted = builder.add("ModelSamplingAuraFlow", {"model": [fast, 0], "shift": _SHIFT})
    model = builder.add("CFGNorm", {"model": [shifted, 0], "strength": 1.0})
    encoder = builder.add(
        "CLIPLoader", {"clip_name": _TEXT_ENCODER, "type": "qwen_image"}, 1, "Loading the AI"
    )
    vae = builder.add("VAELoader", {"vae_name": _VAE})
    reference = builder.add("VAEEncode", {"pixels": [subject, 0], "vae": [vae, 0]})
    needs_body = any(uses_base_body(name, request.described) for name in request.parts)
    body = builder.add("LoadImage", {"image": ""}) if needs_body else None
    shared = _Shared(model, encoder, vae, remover, reference, subject, body)
    saved = [_draw(builder, request, index, shared) for index in range(len(request.parts))]
    return PartsGraph(
        builder.nodes,
        builder.normalized_weights(),
        image,
        body,
        tuple(part for part, _ in saved),
        tuple(check for _, check in saved),
    )


def _edit(  # noqa: PLR0913, PLR0917 - one Qwen edit: prompt, images, reference and batch
    builder: GraphBuilder,
    shared: _Shared,
    text: str,
    images: dict,
    reference: str,
    count: int,
    seed: int,
    label: str,
) -> str:
    prompt = builder.add(
        "TextEncodeQwenImageEditPlus", {"clip": [shared.encoder, 0], "prompt": text} | images
    )
    referenced = builder.add(
        "ReferenceLatent", {"conditioning": [prompt, 0], "latent": [reference, 0]}
    )
    positive = builder.add(
        "FluxKontextMultiReferenceLatentMethod",
        {"conditioning": [referenced, 0], "reference_latents_method": "index_timestep_zero"},
    )
    negative = builder.add("ConditioningZeroOut", {"conditioning": [prompt, 0]})
    latent = builder.add(
        "EmptySD3LatentImage", {"width": PART_SIZE, "height": PART_SIZE, "batch_size": count}
    )
    return builder.add(
        "KSampler",
        {
            "model": [shared.model, 0],
            "positive": [positive, 0],
            "negative": [negative, 0],
            "latent_image": [latent, 0],
            "seed": seed,
            "steps": _STEPS,
            "cfg": 1.0,
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": 1.0,
        },
        2 + 2 * count,
        label,
    )


def _clean(
    builder: GraphBuilder, shared: _Shared, request: PartsRequest, index: int, drawn: str
) -> str:
    # Each variation is its own reference, so the batch is split and cleaned one image at a time.
    name = request.parts[index].strip()
    text = cleanup_prompt(name, request.described)
    seed = request.seed + index
    cleaned = None
    for variation in range(request.count(index)):
        image = builder.add(
            "ImageFromBatch", {"image": [drawn, 0], "batch_index": variation, "length": 1}
        )
        reference = builder.add("VAEEncode", {"pixels": [image, 0], "vae": [shared.vae, 0]})
        sampled = _edit(
            builder,
            shared,
            text,
            {"image1": [image, 0]},
            reference,
            1,
            seed + variation,
            f"Cleaning the {name}",
        )
        decoded = builder.add("VAEDecode", {"samples": [sampled, 0], "vae": [shared.vae, 0]})
        cleaned = (
            decoded
            if cleaned is None
            else builder.add("ImageBatch", {"image1": [cleaned, 0], "image2": [decoded, 0]})
        )
    return cleaned


def _cut_out(builder: GraphBuilder, image: list, remover: str, pad: float) -> str:
    mask = builder.add("RemoveBackground", {"bg_removal_model": [remover, 0], "image": image})
    return builder.add(
        "ImageCropToMask",
        {
            "images": image,
            "masks": [mask, 0],
            "width": PART_SIZE,
            "height": PART_SIZE,
            "pad_factor": pad,
            "grow_mask": 0,
            "background": "#ffffff",
        },
    )


def _draw(
    builder: GraphBuilder, request: PartsRequest, index: int, shared: _Shared
) -> tuple[str, str]:
    name = request.parts[index].strip()
    subject = request.described
    images = {"image1": [shared.subject, 0]}
    if shared.body is not None and uses_base_body(name, subject):
        images["image2"] = [shared.body, 0]
    # Without the VAE the images only guide the text; the subject alone is the latent reference,
    # so the mannequin shapes the body without being copied into it.
    count = request.count(index)
    sampled = _edit(
        builder,
        shared,
        part_prompt(name, subject, request.known),
        images,
        shared.reference,
        count,
        request.seed + index,
        f"Drawing the {name}",
    )
    decoded = builder.add("VAEDecode", {"samples": [sampled, 0], "vae": [shared.vae, 0]})
    if needs_cleanup(name, subject):
        decoded = _clean(builder, shared, request, index, decoded)
    framed = _cut_out(builder, [decoded, 0], shared.remover, _PART_PAD)
    slug = part_slug(name)
    part = builder.add(
        "SaveImage", {"images": [framed, 0], "filename_prefix": f"{request.prefix}{slug}"}
    )
    small = builder.add(
        "ImageScale",
        {
            "image": [decoded, 0],
            "upscale_method": "area",
            "width": CHECK_SIZE,
            "height": CHECK_SIZE,
            "crop": "disabled",
        },
    )
    check = builder.add(
        "SaveImage",
        {"images": [small, 0], "filename_prefix": f"{request.prefix}{CHECK_FOLDER}{slug}"},
    )
    return part, check
