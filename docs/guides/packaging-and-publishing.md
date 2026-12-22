# Packaging and publishing

## Building the zip

```bash
uv run python scripts/build.py
```

The script validates the manifest and builds `dist/wf_create-<version>.zip` with the extension tool bundled inside `bpy`. It is the same format `blender --command extension build` produces.

Retopology needs its engine, which is compiled once per platform before the zip: see `retopology_engine/README.md`. The script says which platforms went in. The zips made by CI and by a release carry both, and `--require-engine` stops the build when one is missing.

## Versioning

Before publishing, bump `version` in `addons/wf_create/blender_manifest.toml` according to SemVer (`.claude/rules/manifest.md`) and note the change in the PR description.

## Publishing a release

A pushed tag publishes the release. The tag must match the manifest version, and the workflow stops when it does not.

```bash
git checkout main && git pull
git tag v1.0.0
git push origin v1.0.0
```

`.github/workflows/release.yml` runs the checks, builds the zip and creates the GitHub release with it. The README's download button points to the latest release.

Publishing from the Releases page on GitHub works too: create the tag there, on `main`, and the workflow adds the zip to that release a few minutes later.

## Installing

Drag the zip into the Blender window, or use Edit → Preferences → Get Extensions → ▾ menu → Install from Disk.
