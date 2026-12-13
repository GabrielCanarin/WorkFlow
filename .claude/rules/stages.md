---
paths:
  - "addons/**"
---

# Rule: Stages (anatomy of an add-on)

Every stage in `addons/wf_<stage>/` is an **independent extension that installs on its own**. When in doubt, copy the pattern of `addons/wf_reference/`. The reasoning is in `docs/pillars/01-one-stage-one-extension.md` and the contract in `docs/pipeline.md`.

## Required anatomy

```text
addons/wf_<stage>/
├── blender_manifest.toml       # identity (manifest.md)
├── __init__.py                 # register/unregister only (registration.md)
├── properties.py               # stage configuration on the Scene (properties.md)
├── core/                       # pure rules, no bpy (core.md)
│   ├── __init__.py
│   ├── contract.py             # keys of the contract between stages
│   └── <domain>.py
├── services/                   # Blender data API (services.md)
│   ├── __init__.py
│   └── <subject>.py
├── operators/                  # one operator per file (operators.md)
│   ├── __init__.py             # classes + register_classes_factory
│   └── <action>.py
└── ui/                         # panels and menus (ui.md)
    ├── __init__.py
    └── panel.py

tests/wf_<stage>/
├── conftest.py                 # registers the stage once per session
├── test_<domain>.py            # core, no scene
└── test_<action>.py            # integration, pytest.mark.blender
```

`preferences.py` and new folders only when there is a concrete use.

## Contract between stages

- A stage **never** imports another stage. The link is the `.blend` file.
- Every object produced gets `obj["wf_stage"] = "<stage>"` and, when there is one, `obj["wf_source_image"]`.
- Output goes to the `WF <Stage>` collection (e.g. `WF Reference`). Stage 2 is the exception: its meshes go to `High Poly` (see `docs/pipeline.md`).
- The next stage finds its input by the previous stage's `wf_stage`, never by object name.
- The keys live in each stage's `core/contract.py`; `tests/test_contract.py` makes sure they all use the same values.
- Changing the contract is a breaking change: ADR, update `docs/pipeline.md` and bump the major `version` of every affected stage.

## Prohibited

- Sharing code between stages by import. If two add-ons need the same small function, duplicate it and test it in both; if it is large, open an ADR first.
- Tests, fixtures or `.blend` files inside `addons/` (they would end up in the zip).
- A stage that needs another one installed in order to register.

## Ready to publish when

- [ ] Suite green and ruff clean
- [ ] Contract applied to the output and tested
- [ ] `scripts/build.py wf_<stage>` builds the zip
- [ ] Stage listed in `docs/pipeline.md`, `README.md` and `README.pt-BR.md`
