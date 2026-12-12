# Pillar 6: Respect the user's file

## Problem

The `.blend` is the user's work. An add-on that deletes, renames or changes what it should not, that cannot be undone with Ctrl+Z, that leaves things registered when disabled or that freezes on large meshes loses the trust of the people using it.

## Rule

Every action can be undone, is non-destructive, idempotent, clean on registration and fast at scale.

## How to apply

- **Undo**: operators that change data have `bl_options = {"REGISTER", "UNDO"}`; the whole action is undone in one step.
- **Non-destructive**: the stage creates its own objects and collections; it does not delete or overwrite what it did not create. When transforming a mesh, prefer generating a new one or working on a marked copy.
- **Idempotent**: `ensure_*` reuses what exists; running twice does not duplicate collections or images.
- **Errors leave no garbage**: a `CANCELLED` path does not leave half-built datablocks.
- **Clean registration**: everything `register` creates, `unregister` removes.
- **Scale**: bulk APIs (`foreach_get`, `numpy`, `bmesh`), never `bpy.ops` in a loop (`.claude/rules/performance.md`).
- **Honest permissions**: only the ones declared in the manifest; network only with `bpy.app.online_access`.

## Example in the repository

`wf_reference` creates the empty with `hide_render = True` (the reference does not show up in renders), reuses the image with `check_existing=True` and the collection with `ensure_collection`. The tests `test_import_image_twice_reuses_collection_and_image` and `test_import_image_missing_file_cancels_without_creating_objects` prove it.

## Common mistakes

- Clearing the scene "to start from scratch".
- Renaming the user's object to the stage's naming pattern.
- A handler registered in `register` and forgotten in `unregister`.
