# ComfyUI API graphs of the Parts card: the vision model suggests the parts, then FLUX.2 Klein
# edits the whole image so it shows one part alone, in the same pose and place, with its hidden
# areas filled in; the background remover cuts it out at the end.
import re
from dataclasses import dataclass
from enum import Enum

from .graphs import JUDGE_MODEL, GraphBuilder

MAX_VARIATIONS = 8
MAX_SUGGESTED = 8
PART_SIZE = 1024
_MAX_NAME_LENGTH = 40
_UNET = "flux-2-klein-base-9b_int8_convrot.safetensors"
_DISTILL = "flux-2-klein-9b_distill_lora_avg_rank_345_bf16.safetensors"
_TEXT_ENCODER = "qwen_3_8b_fp8mixed.safetensors"
_VAE = "ultratex_flux2_vae_fp32.safetensors"
_BACKGROUND_MODEL = "birefnet.safetensors"
_STEPS = 4
SUGGEST_PROMPT = (
    "First line: PERSON if the main subject is a human or humanoid character, otherwise OBJECT. "
    "Then list the separate parts of the main subject that a 3D artist would model as their own "
    "pieces: for a person each clothing item, accessory and held prop; for an object its pieces "
    "(for example shell, wheels, glass, handles). Do not list body parts. Answer with one short "
    f"English name per line, at most {MAX_SUGGESTED} lines, no numbering, no extra words."
)
# The model often skips body, head and hair (real PC tests), so a person always gets them first.
CHARACTER_PARTS = ("Body", "Head", "Hair")
_KEEP = (
    " Keep exactly the same pose, position, size, proportions, colors, materials and details as "
    "in the reference image. Plain pure white background."
)
_LIST_MARK = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")
_NOT_SLUG = re.compile(r"[^a-z0-9]+")


class Role(Enum):
    BODY = "body"
    HEAD = "head"
    ITEM = "item"


_ROLE_NAMES = {
    Role.BODY: {"body", "base body", "bare body", "full body", "corpo"},
    Role.HEAD: {"head", "face", "bald head", "cabeça", "cabeca", "rosto"},
}


@dataclass(frozen=True)
class PartsRequest:
    parts: tuple[str, ...]
    variations: int
    seed: int
    prefix: str
    # Every part on the card, so each prompt can name what to take away.
    known: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.parts:
            raise ValueError("Pick at least one part to generate.")
        if any(not part.strip() for part in self.parts):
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


def part_role(name: str) -> Role:
    key = " ".join(name.lower().split())
    return next((role for role, names in _ROLE_NAMES.items() if key in names), Role.ITEM)


def part_prompt(name: str, known: tuple[str, ...] = ()) -> str:
    # Naming the other parts is what makes the model drop them (real PC tests: without the list
    # the lantern glass kept its frame and the boots kept the dress).
    name = name.strip()
    others = [o.strip() for o in known if o.strip() and o.strip().lower() != name.lower()]
    role = part_role(name)
    removed = "".join(f"the {other}, " for other in others)
    if role is Role.BODY:
        worn = "".join(f"the {other}, " for other in others if part_role(other) is Role.ITEM)
        return (
            f"Show the same character with {worn}all clothing, hair, hat, shoes, accessories "
            "and anything held in the hands removed: only the bare base body wearing a plain "
            "tight light gray sports top and shorts, bald head with the same face, eyes and "
            "expression, barefoot, empty open hands. Arms, hands, legs and feet stay exactly "
            "where they are in the reference image." + _KEEP
        )
    if role is Role.HEAD:
        return (
            "Show only the character's head and neck, completely bald with no hair, no hat and "
            "no accessories, same face and expression. Remove the body and everything else." + _KEEP
        )
    return (
        f"Show only the {name} and nothing else, as if worn or held by an invisible body. "
        f"Remove {removed}any person, body, skin, face and every other object. Fill in every "
        f"part of the {name} that was hidden behind other things, so it is whole. The image must "
        f"contain only the {name}." + _KEEP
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
    lines = [line for line in (text or "").splitlines() if line.strip()]
    kind = _LIST_MARK.sub("", lines[0]).strip().strip(".:").upper() if lines else ""
    if kind in {"PERSON", "OBJECT"}:
        lines = lines[1:]
    names: list[str] = list(CHARACTER_PARTS) if kind == "PERSON" else []
    seen = {name.lower() for name in names}
    for line in lines:
        name = _LIST_MARK.sub("", line).strip().strip(".,;:").strip()
        if not name or len(name) >= _MAX_NAME_LENGTH or name.lower() in seen:
            continue
        name = name[0].upper() + name[1:]
        if part_role(name) is not Role.ITEM:
            if kind == "PERSON":
                continue
            # An object's "body" is its shell, not a bare character body.
            name = f"Main {name.lower()}"
        if name.lower() in seen:
            continue
        seen.add(name.lower())
        names.append(name)
    return names[:MAX_SUGGESTED]


def parts_graph(request: PartsRequest) -> PartsGraph:
    builder = GraphBuilder()
    # The engine names the uploaded image; the run fills it in before queueing the graph.
    image = builder.add("LoadImage", {"image": ""})
    scaled = builder.add(
        "ImageScaleToTotalPixels",
        {
            "image": [image, 0],
            "upscale_method": "lanczos",
            "megapixels": 1.0,
            "resolution_steps": 16,
        },
    )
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
    remover = builder.add("LoadBackgroundRemovalModel", {"bg_removal_name": _BACKGROUND_MODEL})
    reference = builder.add("VAEEncode", {"pixels": [scaled, 0], "vae": [vae, 0]})
    latent = builder.add(
        "RepeatLatentBatch", {"samples": [reference, 0], "amount": request.variations}
    )
    shared = _Shared(model, encoder, vae, remover, reference, latent)
    saved = tuple(_edit(builder, request, index, shared) for index in range(len(request.parts)))
    return PartsGraph(builder.nodes, builder.normalized_weights(), saved)


@dataclass(frozen=True)
class _Shared:
    model: str
    encoder: str
    vae: str
    remover: str
    reference: str
    latent: str


def _edit(builder: GraphBuilder, request: PartsRequest, index: int, shared: _Shared) -> str:
    name = request.parts[index].strip()
    prompt = builder.add(
        "CLIPTextEncode",
        {"text": part_prompt(name, request.known), "clip": [shared.encoder, 0]},
    )
    positive = builder.add(
        "ReferenceLatent", {"conditioning": [prompt, 0], "latent": [shared.reference, 0]}
    )
    negative = builder.add("ConditioningZeroOut", {"conditioning": [prompt, 0]})
    sampled = builder.add(
        "KSampler",
        {
            "model": [shared.model, 0],
            "positive": [positive, 0],
            "negative": [negative, 0],
            "latent_image": [shared.latent, 0],
            "seed": request.seed + index,
            "steps": _STEPS,
            "cfg": 1.0,
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": 1.0,
        },
        2 + request.variations,
        f"Drawing the {name}",
    )
    decoded = builder.add("VAEDecode", {"samples": [sampled, 0], "vae": [shared.vae, 0]})
    mask = builder.add(
        "RemoveBackground", {"bg_removal_model": [shared.remover, 0], "image": [decoded, 0]}
    )
    cropped = builder.add(
        "ImageCropToMask",
        {
            "images": [decoded, 0],
            "masks": [mask, 0],
            "width": PART_SIZE,
            "height": PART_SIZE,
            "pad_factor": 1.1,
            "grow_mask": 0,
            "background": "#ffffff",
        },
    )
    return builder.add(
        "SaveImage",
        {"images": [cropped, 0], "filename_prefix": f"{request.prefix}{part_slug(name)}"},
    )
