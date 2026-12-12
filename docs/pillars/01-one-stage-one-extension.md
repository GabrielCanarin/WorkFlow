# Pillar 1: One stage, one extension

## Problem

A single add-on that does everything, from image to export, grows without limit: every change risks breaking an unrelated stage, users install what they do not use and nobody can test one part in isolation.

## Rule

Each pipeline stage is its own Blender extension, in `addons/wf_<stage>/`, with its own manifest, version and tests. Stages do not import each other; they chain through the data contract in the `.blend`.

## How to apply

- A new stage starts with `/new-stage <name>`.
- A stage finds its input through the previous stage's `wf_stage` mark (`docs/pipeline.md`).
- A stage works even without the others installed; missing input means a false `poll` or a clear message.
- Similar code in two stages is duplicated and tested in both. If it grows, write an ADR before any shared package.

## Example in the repository

`addons/wf_reference/` registers on its own, marks the empty with `wf_stage = "reference"` and puts it in `WF Reference`. No import outside its own package.

## Common mistakes

- `from wf_reference.core import contract` inside another stage.
- Looking up the reference with `bpy.data.objects["REF_..."]` instead of the mark.
- Creating "a common utility" imported by every stage: the extensions stop being installable on their own.
