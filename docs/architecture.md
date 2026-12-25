# Architecture

One-page overview. The reasoning behind each decision is in `docs/pillars/` and `docs/decisions/`.

## One extension, one canvas

```text
Blender                                                      private ComfyUI engine
canvas ──► operators ──► core ──► runtime ─────────────────► its own Python and models,
           (a button)   (builds the graph)  127.0.0.1        on a free local port
                                                                     │
the .blend ◄── services ◄────────────────────────────────── images, meshes, textures
```

The extension is `addons/wf_create/`. The heavy AI work happens in a ComfyUI engine it installs and runs by itself (ADR 0007), so Blender stays usable while a card runs. Retopology runs the same way without that engine: its programs come in the zip, and a second Blender that stays open in the background does the heavy geometry (`addons/wf_create/geometry_worker.py`, ADR 0010), and copies the texture of a high poly to its low poly (`texture_worker.py`, ADR 0015). Nothing leaves the computer: the network is only used to download the engine and the models.

## Layers

```text
ui ──────► operators ──────► services ──────► core
 │             │                               ▲
 └─────────────┴──────► properties ────────────┘
```

| Layer | Folder | Role | Knows Blender? | Test |
|---|---|---|---|---|
| Core | `core/` | Rules: calculation, validation, decisions, contract | No | plain pytest |
| Services | `services/` | Adapter: applies the rules to datablocks through the data API | Data (`bpy.data`, `bmesh`) | pytest + `bpy` |
| Canvas | `canvas/`, `properties.py` | The cards with the user's settings, and this machine's status | Node and property types; reads meshes through `services/` | through the operators |
| Operators | `operators/` | Command: context → core/services → selection and report | Context and operators | `bpy.ops` in tests |
| UI | `ui/` | View: draws properties and buttons | Layout | registration covered |
| Runtime | `runtime/` | OS edge for external programs: downloads, processes, HTTP (ADR 0007) | No (no `bpy`) | plain pytest |

Dependency rules:

- Configuration flows **down**: `properties` → operator → `core`/`services` as parameters.
- Results flow **up**: the service returns the datablock, the operator selects it and reports.
- `core/` depends on nothing; `services/` never call `bpy.context` or `bpy.ops`; `ui/` never changes data.

## Lifecycle

1. Blender loads the extension as `bl_ext.<repository>.wf_create` and calls `register()` from `__init__.py`.
2. A worker thread checks the machine (GPU, driver, memory, disk) and the panel in the `WorkFlow` tab shows the result.
3. The user presses Generate on a card, or Play. The operator reads the card and its wires, `core/` builds the graph and one background job sends it to the engine.
4. A main-thread timer picks up the result, and `services/` put it in the file.
5. `unregister()` stops the engine and undoes everything `register()` did, in reverse order.

## Example: the Generate button of the 3D card

| File | Layer | What it does |
|---|---|---|
| `addons/wf_create/canvas/cards.py` | canvas | `WF_CreateNodeMesh`: the card, its settings and its button |
| `addons/wf_create/operators/generate.py` | operators | Reads the card, starts the job, imports the result |
| `addons/wf_create/core/graphs.py` | core | Builds the graph from image to mesh |
| `addons/wf_create/core/refine.py` | core | Builds the refinement graph |
| `addons/wf_create/runtime/generation.py` | runtime | Uploads, queues, follows progress and fetches the files |
| `addons/wf_create/services/importer.py` | services | Places the mesh at the typed height and marks it |

## Tooling

| Tool | Role | Where its version lives |
|---|---|---|
| Blender 5.2 LTS | Minimum version of the extension | `blender_version_min` in the manifest (ADR 0004) |
| Python 3.13 | Same as Blender 5.2 | `requires-python` in `pyproject.toml` |
| `uv` | Development environment and dependencies | `uv.lock` |
| `bpy` (PyPI) | Blender as a module for tests and builds | `pyproject.toml` (ADR 0003) |
| `pytest` | Tests | `pyproject.toml` |
| `ruff` | Lint and formatting | `pyproject.toml` |
| QuadWild Bi-MDF | Retopology engine, two programs in the zip | `retopology_engine/sources.toml` (ADR 0009) |
| GitHub Actions | CI on every PR | `.github/workflows/ci.yml` |
