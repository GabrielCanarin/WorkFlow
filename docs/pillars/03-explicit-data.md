# Pillar 3: Explicit data, never hidden context

## Problem

`bpy.context` changes with the area, the mode and the window; `bpy.ops` depends on all of it, fails in background mode and records an undo step on every call. Code that reads hidden context works on click and breaks in tests, scripts and batch runs.

## Rule

Only the operator (and the UI's `draw`) reads `bpy.context`. It extracts what it needs (`context.scene`, the selected objects) and passes it on as parameters. Services work with the data API: `bpy.data`, datablock properties, `bmesh`, `foreach_get`.

## How to apply

- Service signatures are always explicit: `ensure_collection(scene, name)`, never `ensure_collection()` reading the active scene.
- Need an effect that only exists as a Blender operator: isolate it in a function with a why comment and a test, and look for a data-based alternative first.
- Do not keep datablocks in variables across executions: after an undo, the Python reference may point to freed memory.

## Example in the repository

`addons/wf_create/services/importer.py` takes the objects, the card, the scene and the placement as parameters, and creates the mesh object with `bpy.data.objects.new`, not with an operator. The glTF importer exists only as an operator, so its calls are isolated in `addons/wf_create/operators/gltf.py`.

## Common mistakes

- `bpy.context.active_object` inside a service.
- `bpy.ops.object.select_all` to clear the selection (use `select_set(False)` on the objects).
- A global cache of `bpy.types.Object`.
