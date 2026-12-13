# Architecture

One-page overview. The reasoning behind each decision is in `docs/pillars/` and `docs/decisions/`.

## A collection of extensions

```text
image ──► wf_reference ──► (stage 2) ──► (stage 3) ──► ... ──► engine-ready asset
              │                 │
              └── .blend ───────┘   stages only talk through the file (docs/pipeline.md)
```

Each stage is a Blender extension in `addons/wf_<stage>/`, with its own manifest, installable on its own. None imports another.

## Layers inside a stage

```text
ui ──────► operators ──────► services ──────► core
 │             │                               ▲
 └─────────────┴──────► properties ────────────┘
```

| Layer | Folder | Role | Knows Blender? | Test |
|---|---|---|---|---|
| Core | `core/` | Rules: calculation, validation, decisions, contract | No | plain pytest |
| Services | `services/` | Adapter: applies the rules to datablocks through the data API | Data (`bpy.data`, `bmesh`) | pytest + `bpy` |
| Properties | `properties.py` | User configuration (`PropertyGroup` on `Scene`) | Property types | covered by operators |
| Operators | `operators/` | Command: context → core/services → selection and report | Context and operators | `bpy.ops` in tests |
| UI | `ui/` | View: draws properties and buttons | Layout | registration covered |
| Runtime | `runtime/` | OS edge for external programs: downloads, processes, HTTP (ADR 0007) | No (no `bpy`) | plain pytest |

Dependency rules:

- Configuration flows **down**: `properties` → operator → `core`/`services` as parameters.
- Results flow **up**: the service returns the datablock, the operator selects it and reports.
- `core/` depends on nothing; `services/` never call `bpy.context` or `bpy.ops`; `ui/` never changes data.

## Lifecycle

1. Blender loads the extension as `bl_ext.<repository>.wf_<stage>` and calls `register()` from `__init__.py`.
2. `register()` registers `properties` → `operators` → `ui`. The stage configuration appears at `Scene.wf_<stage>`.
3. The user tweaks the configuration in the panel in the `WorkFlow` tab and triggers the operator.
4. The operator validates, calls the core and services, and Blender records an undo step.
5. `unregister()` undoes everything in reverse order.

## Example: `wf_reference`

| File | Layer | What it does |
|---|---|---|
| `addons/wf_reference/core/framing.py` | core | Computes the reference's size, position and rotation |
| `addons/wf_reference/core/images.py` | core | Accepted extensions and object name |
| `addons/wf_reference/core/contract.py` | core | Keys of the contract between stages |
| `addons/wf_reference/services/reference.py` | services | Loads the image, ensures the collection, creates the empty |
| `addons/wf_reference/properties.py` | properties | Height, opacity and view |
| `addons/wf_reference/operators/import_image.py` | operators | `wf_reference.import_image` |
| `addons/wf_reference/ui/panel.py` | ui | "Reference" panel in the `WorkFlow` tab |

## Tooling

| Tool | Role | Where its version lives |
|---|---|---|
| Blender 5.2 LTS | Minimum target of the extensions | `blender_version_min` in the manifests (ADR 0004) |
| Python 3.13 | Same as Blender 5.2 | `requires-python` in `pyproject.toml` |
| `uv` | Development environment and dependencies | `uv.lock` |
| `bpy` (PyPI) | Blender as a module for tests and builds | `pyproject.toml` (ADR 0003) |
| `pytest` | Tests | `pyproject.toml` |
| `ruff` | Lint and formatting | `pyproject.toml` |
| GitHub Actions | CI on every PR | `.github/workflows/ci.yml` |
