# ADR 0007: Managed ComfyUI engine for the Create 3D stage

- **Status:** Accepted
- **Date:** 2026-12-13

## Context

The Create 3D stage (`wf_create`, design in `docs/superpowers/specs/2026-12-13-create-3d-stage-design.md`) runs large local AI models (Pixal3D, Hi3D, Direct3D, FLUX.2 Klein, Qwen-Image-Edit, UltraTex). They need PyTorch with CUDA and ComfyUI custom nodes, which cannot run inside Blender's Python. The maintainer's previous add-on drove a ComfyUI Desktop the user installed by hand, with fixed paths; that was one of its main problems. The new requirement is that a regular user installs nothing by hand, creates no account and accepts no license on a website.

Today the repository forbids `pip install` at runtime, network access without the `network` permission, and mutable module state. Driving an external engine touches all three, so the exceptions must be explicit.

## Decision

- `wf_create` installs and manages its own ComfyUI in a fixed per-user folder with no choice to make (Windows: `%LOCALAPPDATA%\WorkFlow\Engine`; elsewhere: `$XDG_DATA_HOME/WorkFlow/Engine` or `~/.local/share/WorkFlow/Engine`; the maintainer reversed the earlier "user picks the folder" decision on 2026-12-13 after testing), separate from any ComfyUI the user already has.
- The install is driven by `uv`, taken from its official PyPI wheel (a zip with a published SHA-256). `uv` installs a managed Python (without touching `PATH` or the Windows registry), creates the engine's virtual environment, installs PyTorch from the official CUDA index and ComfyUI plus custom nodes from source archives pinned to fixed commits. Source archives from `codeload.github.com` are pinned by a full 40-character commit in the URL and may omit size and SHA-256, because GitHub does not guarantee stable archive bytes. Packages go into the engine's environment, never into Blender's Python, so the rule against `pip install` at runtime still holds for the extension itself.
- Every download (uv, ComfyUI, custom nodes, models) is listed in `addons/wf_create/engine.toml` with URL, size, SHA-256 and license, and nothing else is fetched except the Python packages `uv` resolves for the pinned ComfyUI and custom nodes. Downloads resume with HTTP `Range` and are verified before use. Only URLs that download without login are allowed.
- Model files already on the machine (common ComfyUI locations and folders the user adds) are matched by name, size and SHA-256 and used in place through ComfyUI's `extra_model_paths` file. They are never copied, moved or deleted. The extension deletes only files it downloaded itself, recorded in its install state.
- The manifest declares `network` and `files` permissions; every network action checks `bpy.app.online_access` first.
- Code that talks to the operating system (downloads, processes, HTTP to the engine, `nvidia-smi`) lives in a new layer, `runtime/`, which may not import `bpy`. `core/` keeps the pure rules (manifest, install plan, profiles, command line). `operators/` connect them to Blender.
- The engine process handle, the install job, the background downloads and the pending machine check are the only module state allowed: one `EngineSession`, one job slot (ADR 0012 adds a second one for the heat map), one background queue, one pending `MachineReport` and the follow-up of the running job, created in `register()` and closed in `unregister()`. The machine check runs on a worker thread that never touches `bpy`; a persistent main-thread timer copies its result into the WindowManager properties and is removed in `unregister()`, as is the persistent timer that notices a finished job; no modal operator waits for the worker, so Blender can autosave during an install. The engine is also stopped from an `atexit` hook registered in `register()` and removed in `unregister()`, so it stops when Blender quits.
- Supported: NVIDIA on Windows. Linux works for CI and development. AMD and macOS are shown as untested.

## Alternatives considered

### ComfyUI Windows portable archive

- **What it is:** the official `.7z` with an embedded Python and PyTorch.
- **Pros:** one download, well known.
- **Cons:** `.7z` cannot be extracted with the Python standard library, so a 7-Zip binary would ship or be downloaded too; Windows only; the PyTorch build is whatever the archive pins.
- **Why not:** `uv` plus source archives uses only `.zip`, works on Linux for CI and lets the manifest pin each piece.

### Reuse the user's ComfyUI Desktop

- **What it is:** the previous add-on's approach.
- **Pros:** no install step.
- **Cons:** requires a manual install, breaks on Desktop updates, changes the user's environment when installing nodes.
- **Why not:** contradicts "ready to use"; kept only as an optional model folder.

### Do nothing

The stage cannot run without an engine.

## Consequences

- **Positive:** one-click install, reproducible versions, no change to the user's other ComfyUI, testable on Linux CI.
- **Negative:** about 77 to 81 GB on disk; installs take a long time on slow connections; the extension carries the responsibility for a second Python environment; Python packages resolved by `uv` are not hashed in the manifest.
- **Neutral:** a new `runtime/` layer exists only in stages that drive external programs.

## How to revert

Remove `runtime/`, `engine.toml` and the install and engine operators from `wf_create`, and point the stage at a user-provided ComfyUI address in the preferences.
