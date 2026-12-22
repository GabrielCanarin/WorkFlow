<div align="center">

# WorkFlow Create 3D

**Turn one image into textured 3D models, inside Blender, on your own PC.**

No account. No credits. No upload. Free and open source.

[![Download](https://img.shields.io/badge/Download-latest%20version-e87d0d?style=for-the-badge&logo=blender&logoColor=white)](https://github.com/GabrielCanarin/WorkFlow./releases/latest)
[![Blender 5.2 or newer](https://img.shields.io/badge/Blender-5.2%2B-265787?style=for-the-badge)](https://www.blender.org/download/)
[![NVIDIA with 8 GB or more](https://img.shields.io/badge/NVIDIA-8%20GB%2B-5a8f00?style=for-the-badge)](#will-it-run-on-my-pc)
[![License GPL-3.0](https://img.shields.io/badge/license-GPL--3.0-555?style=for-the-badge)](LICENSE)

**English** | [Português](README.pt-BR.md)

![A picture of a character on the left and the same character as a turning, textured 3D model on the right](docs/images/hero.gif)

</div>

WorkFlow Create 3D is a Blender extension. You give it a picture, it gives you a mesh with UVs and PBR textures in your scene. The AI models run on your graphics card, so your images never leave your computer and you can generate as many times as you like.

If this is the kind of tool you want to exist, **leave a star**. It is how other Blender artists find it.

## See it work

Drop an image on the canvas and press Generate. This is a real recording, sped up.

![The Create 3D canvas in Blender: an image card, a 3D card and a texture card run one after the other while the model appears in the 3D view](docs/images/canvas.gif)

## Take a character apart

One picture of a dressed character can become separate meshes: helmet, armor, sword, shield. The AI lists the parts it sees, draws each one alone and complete, then models and paints them one by one. You pick which parts you want.

![A knight picture and the separate 3D models made from it](docs/images/parts.jpg)

It is not tuned for one kind of image. Characters, creatures, props, vehicles and animals go through the same steps.

## What you get

- **A canvas made of cards.** Image, Parts, Part, Views, 3D and Texture. Wire them, press Play, watch the results show up in the scene.
- **Sharp geometry.** Pixal3D builds the shape and Hi3D carves the fine detail from your picture, up to 1,000,000 faces, ready to sculpt or bake from.
- **Real PBR textures.** Color, metal, roughness and ambient occlusion in 1K, 2K or 4K, already plugged into a Blender material and saved as PNG files.
- **Up to 8 variations per part.** Keep the one you like and redo only the one you don't.
- **Extra views.** Let the AI draw the back and the sides, or add your own pictures, so the model does not have to guess them.
- **You stay in control.** Play, next step, pause and stop. Blender stays usable while the engine works.
- **One-click engine.** The extension installs its own private AI engine. No Python, no terminal, no ComfyUI knowledge needed. Already have ComfyUI models? It finds and reuses them.

![Textured models made with the extension, each next to the picture it came from](docs/images/gallery.jpg)

## Will it run on my PC?

| | Minimum | Recommended |
|---|---|---|
| Graphics card | NVIDIA with **8 GB** of VRAM | NVIDIA with **12 GB** or more |
| Memory (RAM) | **16 GB** | **32 GB** |
| Free disk space | **90 GB** | **100 GB**, on an SSD |
| NVIDIA driver | 580 or newer | The latest |
| System | Windows 10 or 11, 64-bit | Windows 11 |
| Blender | 5.2 LTS | 5.2 LTS or newer |

The panel checks all of this for you before it downloads anything.

**Why so much disk?** The AI models live on your machine instead of on a server.

| What | Size |
|---|---|
| AI models | 77 GB (73 GB on 8 GB cards) |
| Engine: Python, PyTorch and ComfyUI | 5 GB |
| **Total after the install** | **about 82 GB** |

That is one download, once. It resumes if you close Blender or lose the connection, and it skips the ComfyUI models you already have. Expect around two hours on a 100 Mbps line. One button in the preferences removes everything.

AMD and Intel cards and macOS are not supported yet. Linux has not been tested.

The extension was developed and measured on an RTX 5070 with 12 GB and 32 GB of RAM. The 8 GB minimum is an estimate that still needs testers. If you have an 8 GB card, [tell us how it went](https://github.com/GabrielCanarin/WorkFlow./issues).

## How long does it take?

Measured on the RTX 5070 with 12 GB:

| Step | Time |
|---|---|
| Quick draft mesh | about 25 seconds |
| Mesh with refined detail | 3 to 4 minutes |
| 2K texture, all maps | about 1 minute |
| One separated part, drawn and checked | 1 to 2 minutes |

The first run of the day takes longer, because the models have to load.

## Install

1. **[Download the latest version](https://github.com/GabrielCanarin/WorkFlow./releases/latest)** (`wf_create-<version>.zip`) and drag the zip into the Blender window.
2. In Edit → Preferences → System → Network, turn on **Allow Online Access**.
3. In the 3D view press `N`, open the **WorkFlow** tab and press **Install AI engine**.
4. When the panel says Ready, press **Create 3D**.

## Your first model

1. Load a picture on the Image card, or copy one from anywhere and press `Ctrl+V` over the canvas.
2. Press **Generate** on the 3D card. The mesh lands in your scene at the height you typed.
3. Press **Generate** on the Texture card.

To split the picture into parts instead, press **Play** on the canvas header and let it run.

Good pictures make good models: one subject, whole in the frame, evenly lit, on a plain background. For characters, a T-pose or an A-pose works best.

## Good to know

- The meshes are high poly. Retopology and rigging are up to you for now.
- Thin things such as chains, loose hair and lace are the hardest. Try another variation or generate again.
- Glass comes out as a solid surface.
- The AI invents what the picture does not show. Use the Views card when the back matters.

## Can I use the results in paid work?

The extension is free software (GPL-3.0). The AI models belong to their authors, and each one has its own licence:

| Step | Models | Licence |
|---|---|---|
| Parts and Views | SAM 3.1, Qwen3-VL, Qwen-Image-Edit, BiRefNet | SAM License, Apache-2.0, MIT |
| 3D | Pixal3D, Hi3D, DINOv3, MoGe-2 | MIT, Hi3D Open License 1.0 |
| Texture | FLUX.2 Klein 9B, UltraTex | FLUX Non-Commercial License |

The Texture step is the one to watch: its model may not be run for commercial purposes without a [licence from Black Forest Labs](https://bfl.ai/licensing). Hi3D allows commercial use and adds conditions for large companies. Read the licences before you sell anything. This is a summary, not legal advice.

## Questions

**Does it send my images anywhere?** No. The engine runs on your machine and only listens to your own computer (`127.0.0.1`). It goes online to download the engine and the models, and that is all.

**Does it touch my ComfyUI?** No. It has its own folder. It reads the models you already have and never changes or deletes them.

**Can I put the models on another drive?** Not yet. The engine goes to `%LOCALAPPDATA%\WorkFlow\Engine`. Models you already keep elsewhere can be added in the extension preferences.

**How do I uninstall it?** Press **Remove Engine** in the extension preferences, then remove the extension.

## Help it grow

- **Star the repository.** It takes a second and it helps a lot.
- **Show what you made** or report what broke in the [issues](https://github.com/GabrielCanarin/WorkFlow./issues).
- **Test it on your graphics card** and tell us the model, the VRAM and the times.
- **Send code.** Start with [getting started](docs/guides/getting-started.md) and the [architecture](docs/architecture.md). The tests run without Blender or a graphics card:

```bash
uv sync
uv run pytest
```

## Built on

[Blender](https://www.blender.org/), [ComfyUI](https://github.com/comfyanonymous/ComfyUI), [Pixal3D](https://github.com/TencentARC/Pixal3D), Hi3D, UltraTex, [Qwen](https://github.com/QwenLM), [SAM 3](https://github.com/facebookresearch/sam3), [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) and [FLUX.2](https://github.com/black-forest-labs/flux2). Thank you to everyone who publishes their work.

## Licence

The code is under [GPL-3.0-or-later](LICENSE). The AI models keep their own licences.
