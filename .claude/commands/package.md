---
description: Validates and builds the installable zip of the add-on
---

Package the extension.

1. Run `/run-tests`. If anything fails, stop and show it.
2. Check that the `version` in `blender_manifest.toml` was bumped according to SemVer (`.claude/rules/manifest.md`) since the last tag. If not, ask the user for the new version.
3. `uv run python scripts/build.py`
4. Name the zip created in `dist/` and explain how to install it: drag it into Blender, or Edit → Preferences → Get Extensions → ▾ menu → Install from Disk.

Do not publish anywhere or create a release unless the user asks. A release is a pushed `v<version>` tag (`docs/guides/packaging-and-publishing.md`).
