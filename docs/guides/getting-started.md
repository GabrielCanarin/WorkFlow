# Getting started

## Requirements

| Tool | Version | What for |
|---|---|---|
| [uv](https://docs.astral.sh/uv/) | current | Installs Python 3.13 and the development dependencies |
| Git | current | Version control |
| Blender | 5.2 LTS or newer | Using and manually testing the extensions |

An installed Blender is not needed to run the tests or build the zips: the environment uses `bpy` from PyPI (ADR 0003).

## First time

```bash
git clone https://github.com/GabrielCanarin/WorkFlow..git
cd WorkFlow.
uv sync
uv run pytest
```

All green means the environment is ready. `uv sync` downloads `bpy` (a few hundred MB) once.

## Trying it in real Blender

1. Build the zip: `uv run python scripts/build.py wf_reference`.
2. In Blender: Edit → Preferences → Get Extensions → ▾ menu → Install from Disk → `dist/wf_reference-<version>.zip`.
3. After changing the code, build the zip again and reinstall. To iterate faster, create a local extensions repository (Preferences → Get Extensions → Repositories → `+` → Add Local Repository) in a folder that holds a symbolic link to `addons/wf_reference`, and restart Blender after each change.

## Next steps

- Architecture: `docs/architecture.md`.
- Creating a stage: `docs/guides/creating-a-stage.md`.
