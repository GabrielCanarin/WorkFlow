# ADR 0008: One plugin instead of one extension per stage

- **Status:** Accepted
- **Date:** 2026-12-22
- **Supersedes:** ADR 0001

## Context

The project started as a collection of extensions, one per stage from image to export. Two existed: `wf_reference`, which loaded an image as a sized reference, and `wf_create`, which turns an image into textured 3D models. `wf_create` takes its image on its own canvas and never used `wf_reference`. It grew into the whole product: engine, parts, views, mesh, refinement and texture. The other stages were never started.

A visitor to the repository read about five stages, found one that mattered and had to work out which zip to install.

## Decision

- The project ships one extension, `addons/wf_create/`. `wf_reference` is removed; its code stays in the git history.
- The id stays `wf_create` and the marks on meshes (`wf_stage`, `wf_source_image`, `wf_card`) keep their values, so installs and saved files go on working.
- New steps, such as retopology, become cards on the same canvas.
- The plugin starts its public life at version 1.0.0. A pushed `v<version>` tag builds the zip and publishes it as a GitHub release.

## Alternatives considered

### Keep the collection and only feature `wf_create`

- **Pros:** no change to the code or the rules.
- **Cons:** docs, tests and rules keep describing stages that do not exist.
- **Why not:** it is the confusion this decision removes.

### Rename the extension to `workflow`

- **Pros:** the id matches the project's name.
- **Cons:** Blender treats a new id as another add-on: people would lose their preferences and the canvases saved in their files.
- **Why not:** nobody sees the id.

## Consequences

- **Positive:** one download, one install, one thing to explain; simpler tests and rules.
- **Negative:** a step cannot be installed alone; the sized reference image is gone (Blender's own image empties cover it).

## How to revert

Restore `addons/wf_reference/` and its tests from the history before this decision, and bring back ADR 0001 with its rules.
