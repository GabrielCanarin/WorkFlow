# Packaging and publishing

## Building the zips

```bash
uv run python scripts/build.py                  # every stage
uv run python scripts/build.py wf_reference     # just one
```

The script validates the manifest and builds `dist/wf_<stage>-<version>.zip` with the extension tool bundled inside `bpy`. It is the same format `blender --command extension build` produces.

## Versioning

Before building a zip to distribute, bump the manifest `version` according to SemVer (`.claude/rules/manifest.md`) and note the change in the PR description.

## Installing

Blender → Edit → Preferences → Get Extensions → ▾ menu → Install from Disk → pick the zip.

## Publishing

Publishing (GitHub Releases or Blender's official extensions platform) is not defined yet. When it is, it becomes an ADR and this page is updated.
