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
├── state.py                    # the engine session and the background jobs (ADR 0007, ADR 0012)
├── geometry_worker.py          # the steps of a retopology, in a background Blender (ADR 0010)
├── reflow_worker.py            # runs the path of reflow/ in a process of its own (ADR 0019)
├── texture_worker.py           # copies maps to a low poly, in one of its own (ADR 0015)
├── sides_check.py              # timer that compares the sides of the mesh in the panel (ADR 0011)
├── heat_reader.py              # timer that reads the heat map of the mesh on screen (ADR 0012)
├── heat_brush.py               # the brush of the heat map: its aim and its stroke (ADR 0012)
├── flow_pen.py                 # the pen that draws the lines the edges follow (ADR 0013)
├── flow_knife.py               # the knife that cuts the mesh into parts (ADR 0020)
├── parts_on_screen.py          # timer that divides the mesh on screen along the cuts (ADR 0020)
├── flow_on_screen.py           # those lines and their reflections on the mesh on screen (ADR 0013)
├── selection.py                # which mesh the retopology panel works on
├── on_screen.py                # what the 3D view shows and which brush, pen or knife is in hand
├── quad_engine/                # settings of the retopology programs; bin/ is compiled (ADR 0009)
├── core/                       # pure rules, no bpy (core.md)
├── runtime/                    # downloads, processes, HTTP; no bpy (ADR 0007)
├── services/                   # Blender data API (services.md)
├── reflow/                     # from a mesh to rows along its lines (ADR 0019)
│   ├── guides/                 # the lines that lead the rows
│   ├── tubes/                  # thin tubes and round bodies, laid as rings
│   ├── rows/                   # the quads of the engine, with their rows laid again
│   ├── polish/                 # fewer irregular vertices, and the mark of a mesh
│   ├── limbs/                  # level rows round arms, legs and handles
│   ├── rings/                  # closed rows round forms that stand out and small drawn circles
│   └── cuts/                   # a mesh made in parts that fit along the cuts (ADR 0020)
├── canvas/                     # the node tree, its sockets and its cards
├── operators/                  # user actions (operators.md)
└── ui/                         # panel, menus and header (ui.md)

tests/wf_create/
├── conftest.py                 # registered add-on, fake engine and file server
└── test_<module or action>.py
```

A new folder only appears with a concrete use.

## The reflow layer

- `reflow/` imports `runtime/`, `services/` and `core/`. Nothing imports `reflow/` but `reflow_worker.py`, which the user's Blender starts through `runtime/reflow.py`.
- `path.py` takes a mesh from its triangles to the quads that are handed over, `maker.py` runs the engine in the middle, and `steps.py` knows the order of the steps after it. They decide what happens when a step fails. A step takes a shape and a mesh and gives back a mesh. It never reads a file or a setting.
- The modules right in `reflow/` are shared by the steps. What only one step needs lives in its folder.
- Its C++ is in `retopology_engine/native/` (`native.md`).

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
