---
description: Validates and builds the installable zip of one or all stages
argument-hint: "[wf_<stage> ...]"
---

Package the extensions: **$ARGUMENTS** (all of them if empty).

1. Run `/run-tests`. If anything fails, stop and show it.
2. Check that the `version` in `blender_manifest.toml` was bumped according to SemVer (`.claude/rules/manifest.md`) since the last tag. If not, ask the user for the new version.
3. `uv run python scripts/build.py $ARGUMENTS`
4. List the zips created in `dist/` and explain how to install them: Blender → Edit → Preferences → Get Extensions → ▾ menu → Install from Disk.

Do not publish anywhere or create a release unless the user asks.
