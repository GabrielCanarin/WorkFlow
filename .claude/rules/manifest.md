---
paths:
  - "addons/*/blender_manifest.toml"
---

# Rule: `blender_manifest.toml`

Every stage is a Blender extension. The manifest is its identity. `tests/test_manifests.py` enforces the rules below.

## Required standard

```toml
schema_version = "1.0.0"

id = "wf_<stage>"
version = "0.1.0"
name = "WorkFlow <Stage>"
tagline = "Stage N: <what it delivers>"
maintainer = "Gabriel Canarin Salazar"
type = "add-on"
website = "https://github.com/GabrielCanarin/WorkFlow."

tags = ["3D View"]

blender_version_min = "5.2.0"

license = ["SPDX:GPL-3.0-or-later"]
copyright = ["2026 Gabriel Canarin Salazar"]
```

- `id` equal to the folder name, with the `wf_` prefix.
- `version` in SemVer: fixes bump the patch, new features bump the minor, breaking the stage contract bumps the major.
- `blender_version_min` is the same for every stage (ADR 0004). If it changes, change it in every stage and in the test.
- `tagline` up to 64 characters, no trailing period.
- `tags` only from Blender's official list.
- `[permissions]` only for what the stage uses, with a short reason without a trailing period: `files` (read/write disk), `network`, `clipboard`. If it uses the network, check `bpy.app.online_access` first.
- Third-party wheels only with an ADR, in `wheels = [...]`, for every declared platform.

## Prohibited

- `bl_info` in `__init__.py`.
- Permissions declared "just in case".
- Different Blender versions between stages.

## Checklist

- [ ] `uv run pytest tests/test_manifests.py` green
- [ ] `uv run python scripts/build.py wf_<stage>` builds the zip without warnings
