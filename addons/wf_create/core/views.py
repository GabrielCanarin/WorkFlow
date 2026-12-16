# The Views card's sides of an object and the ComfyUI graph that draws the missing ones from the
# user's image with Qwen Image Edit and its camera angles LoRA.
from dataclasses import dataclass

from .graphs import GraphBuilder
from .parts_graph import (
    EDIT_LIGHTNING,
    EDIT_SHIFT,
    EDIT_STEPS,
    EDIT_TEXT_ENCODER,
    EDIT_UNET,
    EDIT_VAE,
)
from .sides import VIEW_ORDER, View

ANGLES_LORA = "qwen-image-edit-2511-multiple-angles-lora.safetensors"
# The strength the earlier AZE add-on settled on, kept for the real PC tests.
_ANGLES_STRENGTH = 0.9


# The angles LoRA turns the camera from wherever the source image was taken.
_TURNS = {
    0: "<sks> front view eye-level shot medium shot",
    1: "<sks> right side view eye-level shot medium shot",
    2: "<sks> back view eye-level shot medium shot",
    3: "<sks> left side view eye-level shot medium shot",
}


def turn_prompt(reference: View, target: View) -> str:
    if reference is target:
        raise ValueError(f"The {target.label.lower()} view is the image itself.")
    turn = (VIEW_ORDER.index(target) - VIEW_ORDER.index(reference)) % len(VIEW_ORDER)
    return _TURNS[turn]


@dataclass(frozen=True)
class ViewsRequest:
    reference: View
    targets: tuple[View, ...]
    seed: int
    prefix: str

    def __post_init__(self) -> None:
        if not self.targets:
            raise ValueError("Tick at least one view to generate.")
        if self.reference in self.targets:
            raise ValueError(f"The {self.reference.label.lower()} view is your image already.")
        if len(set(self.targets)) != len(self.targets):
            raise ValueError("Each view can be generated once per run.")


@dataclass(frozen=True)
class ViewsGraph:
    nodes: dict[str, dict]
    weights: dict[str, tuple[float, str]]
    saves: dict[View, str]


def views_graph(request: ViewsRequest) -> ViewsGraph:
    builder = GraphBuilder()
    # The engine names the uploaded image; the run fills it in before queueing the graph.
    image = builder.add("LoadImage", {"image": ""})
    unet = builder.add(
        "UNETLoader", {"unet_name": EDIT_UNET, "weight_dtype": "default"}, 2, "Loading the AI"
    )
    fast = builder.add(
        "LoraLoaderModelOnly",
        {"model": [unet, 0], "lora_name": EDIT_LIGHTNING, "strength_model": 1.0},
    )
    angles = builder.add(
        "LoraLoaderModelOnly",
        {"model": [fast, 0], "lora_name": ANGLES_LORA, "strength_model": _ANGLES_STRENGTH},
    )
    shifted = builder.add("ModelSamplingAuraFlow", {"model": [angles, 0], "shift": EDIT_SHIFT})
    model = builder.add("CFGNorm", {"model": [shifted, 0], "strength": 1.0})
    encoder = builder.add(
        "CLIPLoader", {"clip_name": EDIT_TEXT_ENCODER, "type": "qwen_image"}, 1, "Loading the AI"
    )
    vae = builder.add("VAELoader", {"vae_name": EDIT_VAE})
    scaled = builder.add(
        "ImageScaleToTotalPixels",
        {
            "image": [image, 0],
            "upscale_method": "lanczos",
            "megapixels": 1.0,
            "resolution_steps": 1,
        },
    )
    source = {"clip": [encoder, 0], "vae": [vae, 0], "image1": [scaled, 0]}
    negative = builder.add("TextEncodeQwenImageEditPlus", source | {"prompt": ""})
    latent = builder.add("VAEEncode", {"pixels": [scaled, 0], "vae": [vae, 0]})
    saves = {}
    for target in request.targets:
        positive = builder.add(
            "TextEncodeQwenImageEditPlus",
            source | {"prompt": turn_prompt(request.reference, target)},
        )
        sampled = builder.add(
            "KSampler",
            {
                "model": [model, 0],
                "positive": [positive, 0],
                "negative": [negative, 0],
                "latent_image": [latent, 0],
                "seed": request.seed,
                "steps": EDIT_STEPS,
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
            },
            2,
            f"Drawing the {target.label.lower()} view",
        )
        decoded = builder.add("VAEDecode", {"samples": [sampled, 0], "vae": [vae, 0]})
        saves[target] = builder.add(
            "SaveImage",
            {
                "images": [decoded, 0],
                "filename_prefix": f"{request.prefix}view_{target.value.lower()}",
            },
        )
    return ViewsGraph(builder.nodes, builder.normalized_weights(), saves)
