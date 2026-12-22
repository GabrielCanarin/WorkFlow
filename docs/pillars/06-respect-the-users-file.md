# Pillar 6: Respect the user's file

## Problem

The `.blend` is the user's work. An add-on that deletes, renames or changes what it should not, that cannot be undone with Ctrl+Z, that leaves things registered when disabled or that freezes on large meshes loses the trust of the people using it.

## Rule

Every action can be undone, is non-destructive, idempotent, clean on registration and fast at scale.

## How to apply

- **Undo**: operators that change data have `bl_options = {"REGISTER", "UNDO"}`; the whole action is undone in one step.
- **Non-destructive**: the add-on creates its own objects and collections; it does not delete or overwrite what it did not create. When transforming a mesh, prefer generating a new one or working on a marked copy.
- **Idempotent**: `ensure_*` reuses what exists; running twice does not duplicate collections or images.
- **Errors leave no garbage**: a `CANCELLED` path does not leave half-built datablocks.
- **Clean registration**: everything `register` creates, `unregister` removes.
- **Scale**: bulk APIs (`foreach_get`, `numpy`, `bmesh`), never `bpy.ops` in a loop (`.claude/rules/performance.md`).
- **Honest permissions**: only the ones declared in the manifest; network only with `bpy.app.online_access`.

## Example in the repository

Every Generate adds a new mesh and leaves the earlier ones alone, a failed import leaves nothing behind, and a run never lands in another file. The tests `test_a_second_mesh_leaves_the_first_one_visible_and_unchanged`, `test_import_glb_reports_a_broken_file_and_keeps_nothing` and `test_a_generation_never_imports_into_another_file` prove it.

## Common mistakes

- Clearing the scene "to start from scratch".
- Renaming the user's object to the add-on's naming pattern.
- A handler registered in `register` and forgotten in `unregister`.
