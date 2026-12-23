# Getting started

## Requirements

| Tool | Version | What for |
|---|---|---|
| [uv](https://docs.astral.sh/uv/) | current | Installs Python 3.13 and the development dependencies |
| Git | current | Version control |
| Blender | 5.2 LTS or newer | Using and manually testing the extension |

An installed Blender is not needed to run the tests or build the zip: the environment uses `bpy` from PyPI (ADR 0003).

## First time

```bash
git clone https://github.com/GabrielCanarin/WorkFlow.git
cd WorkFlow
uv sync
uv run pytest
```

All green means the environment is ready. `uv sync` downloads `bpy` (a few hundred MB) once.

## Trying it in real Blender

1. Build the zip: `uv run python scripts/build.py`. To try retopology, compile its engine once before (`retopology_engine/README.md`).
2. Drag `dist/wf_create-<version>.zip` into the Blender window.
3. After changing the code, build the zip again and reinstall. To iterate faster, create a local extensions repository (Preferences → Get Extensions → Repositories → `+` → Add Local Repository) in a folder that holds a symbolic link to `addons/wf_create`, and restart Blender after each change.

## Installing the AI engine

The add-on runs a private ComfyUI engine on the user's machine (ADR 0007). It needs Windows 10 or 11 64-bit, an NVIDIA GPU (8 GB minimum, 12 GB recommended), 90 GB of free disk and online access enabled in Blender.

1. Install the zip, then open the WorkFlow tab in the 3D View sidebar.
2. Wait a moment: the panel checks the computer by itself. If something is below the requirements it lists each problem, and below the minimum you tick "I understand it may not work" to go on.
3. Press Install AI engine. The engine goes into `%LOCALAPPDATA%\WorkFlow\Engine` (`~/.local/share/WorkFlow/Engine` on Linux); there is no folder to pick. Models found on the machine (ComfyUI Desktop, the portable build, `Documents/ComfyUI*`) are used in place and never copied or deleted. The install resumes from where it stopped if Blender closes or the user cancels (the panel then shows Paused and a Resume button). Extra models keep downloading in the background and can be paused from the panel.
4. There is no Start button: the engine starts when a card needs it, binds to `127.0.0.1` and stops with Blender.
5. Optional: in the extension preferences, add folders that already hold ComfyUI models, or press Remove Engine to delete everything the extension installed (models found elsewhere and your own files are kept).

On the reference machine (RTX 5070 12 GB, Windows 11), with every model already present in a ComfyUI Desktop install, the install took about 8 minutes and downloaded about 2.5 GB (Python, PyTorch cu130 and the ComfyUI requirements).

## Creating your first 3D model

The canvas turns one image into a mesh, then paints it.

1. With the engine installed, press Create 3D at the top of the WorkFlow panel. It opens the "Create 3D" workspace: the canvas on the left, the 3D view on the right. The canvas is saved in the `.blend`.
2. On the Image card, load an image file with the folder button, or copy an image anywhere (a browser, an image editor) and press Ctrl+V with the mouse over the canvas: it goes on the active Image card, or the first one when no Image card is active. Pasted images are saved as PNG files in `%LOCALAPPDATA%\WorkFlow\Pasted` (`~/.local/share/WorkFlow/Pasted` on Linux), so the `.blend` does not grow. Elsewhere in the node editors, Ctrl+V keeps pasting nodes. Remove Background is on by default and is skipped when the image already has transparency.
3. On the 3D card, set Height (m), the real height of the subject (1 m by default). Final Faces sets the face count of the mesh (300,000 by default, up to 1,000,000). Refine is off by default. Tick it for more detail: after the first mesh, Hi3D adds fine detail from the image, and Final Faces hides because the refined mesh keeps its detail, up to 1,000,000 faces. If refining tears the mesh, the card keeps the unrefined one and says so. On the reference machine, with the engine already running, a mesh takes about 25 seconds and refining adds about 3 minutes. Place the 3D cursor where the model should stand and press Generate. The engine starts by itself when it is off; Blender stays usable and Cancel stops the run.
4. The mesh lands in the `High Poly` collection, shaded smooth, at the typed height, standing on the ground (z = 0) under the 3D cursor position from when Generate was pressed. Each Generate adds a new mesh named after the image (`Shark`, then `Shark.001`...) and leaves the earlier ones untouched; show, hide or delete them in the outliner.
5. The Texture card paints the newest mesh of the 3D card wired into it, and shows its name. On the Texture card, pick the Size (2K by default) and tick the maps you want: Color, Metal, Roughness and AO (all on by default). Press Generate. The image that made the mesh is used. The texture goes on the mesh itself in a material named `M_<mesh>`, and the PNG files go in `textures/<mesh>/` beside the `.blend` (packed into the file while it is unsaved). Generating again replaces the texture; maps left unticked keep their earlier images. On the reference machine a 2K texture takes about 45 to 50 seconds and AO alone about 1 second.

## Next steps

- Architecture: `docs/architecture.md`.
- The cards and what each one delivers: `docs/pipeline.md`.
- Publishing a version: `docs/guides/packaging-and-publishing.md`.
