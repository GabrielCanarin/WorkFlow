---
paths:
  - "addons/**"
---

# Rule: Add-on anatomy

The project ships one extension, `addons/wf_create/` (ADR 0008). The reasoning is in `docs/pillars/01-one-plugin-independent-cards.md`, the cards and the marks on meshes in `docs/pipeline.md`.

## Folders

```text
addons/wf_create/
├── blender_manifest.toml       # identity (manifest.md)
├── engine.toml                 # every file the engine downloads, pinned (ADR 0007)
├── __init__.py                 # register/unregister only (registration.md)
├── properties.py               # machine and engine status, never saved (properties.md)
├── preferences.py              # settings kept per user (properties.md)
├── state.py                    # the engine session and the background jobs (ADR 0007, 0012 and 0014)
├── geometry_worker.py          # heavy geometry, run by a background Blender (ADR 0010)
├── sides_check.py              # timer that compares the sides of the mesh in the panel (ADR 0011)
├── heat_reader.py              # timer that reads the heat map of the mesh on screen (ADR 0012)
├── heat_brush.py               # the brush of the heat map: its aim and its stroke (ADR 0012)
├── crease_reader.py            # timer that finds the creases of the mesh on screen (ADR 0014)
├── crease_eraser.py            # the eraser that takes a crease away from the quads (ADR 0014)
├── flow_pen.py                 # the pen that draws the lines the edges follow (ADR 0013)
├── selection.py                # which mesh the retopology panel works on
├── on_screen.py                # what the 3D view shows and which brush or pen is in hand
├── quad_engine/                # settings of the retopology programs; bin/ is compiled (ADR 0009)
├── core/                       # pure rules, no bpy (core.md)
├── runtime/                    # downloads, processes, HTTP; no bpy, mathutils is fine (ADR 0007)
├── services/                   # Blender data API (services.md)
├── canvas/                     # the node tree, its sockets and its cards
├── operators/                  # user actions (operators.md)
└── ui/                         # panel, menus and header (ui.md)

tests/wf_create/
├── conftest.py                 # registered add-on, fake engine and file server
└── test_<module or action>.py
```

A new folder only appears with a concrete use.

## Cards

- One card does one job and works on its own: it reads its settings and its wires, never another card's internals.
- A card's settings are its properties, saved in the `.blend` with the canvas.
- A generated mesh gets the marks in `core/contract.py` and goes to the `High Poly` collection.
- Files people already have carry those marks. Changing one is a breaking change: ADR, `docs/pipeline.md` and a major `version` bump.

## Prohibited

- Tests, fixtures or `.blend` files inside `addons/` (they would end up in the zip).
- Finding a generated mesh by its name, which the user may change.

## Ready to publish when

- [ ] Suite green and ruff clean
- [ ] `uv run python scripts/build.py` builds the zip
- [ ] `docs/pipeline.md`, `README.md` and `README.pt-BR.md` match what the add-on does
