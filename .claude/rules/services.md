---
paths:
  - "addons/*/services/**/*.py"
---

# Rule: Services (Blender data API)

| | |
|---|---|
| **Where** | `addons/wf_<stage>/services/` |
| **Name** | the subject it handles: `reference.py`, `mesh_cleanup.py` |
| **Test** | `tests/wf_<stage>/test_<case>.py` with `pytest.mark.blender`, through the operator or calling the service. **Required** |
| **Header** | required |

## Responsibility

Doing the work in the `.blend` file: creating, reading and changing datablocks. It is the **adapter** between the core and Blender: it turns datablocks into values for `core/` and applies the result from `core/` back onto datablocks.

## Required standard

- Receives **everything as parameters**: `scene`, `collection`, `obj`, `mesh`, `image`. Never looks anything up in `bpy.context`.
- Uses the data API: `bpy.data.*.new/load/remove`, datablock properties, `bmesh`, `foreach_get/foreach_set`.
- **Never `bpy.ops`**: it depends on context, mode and area, is slow in loops and breaks in background mode. If something only exists as an operator, isolate it in a `_with_override` function with a why comment and a test.
- Short functions named with verbs: `load_image`, `ensure_collection`, `create_reference`.
- `ensure_*` is idempotent: it reuses what exists and only creates what is missing.
- Returns the created or changed datablock so the operator can select it and report.
- Blender errors (`RuntimeError` when loading a file, for example) bubble up to the operator; the service neither swallows nor reports them.
- Marks what it produced with the keys from `core/contract.py`.

## Canonical example

`addons/wf_reference/services/reference.py`:

```python
def ensure_collection(scene: bpy.types.Scene, name: str) -> bpy.types.Collection:
    collection = bpy.data.collections.get(name)
    if collection is None:
        collection = bpy.data.collections.new(name)
    if collection.name not in scene.collection.children:
        scene.collection.children.link(collection)
    return collection
```

## Prohibited

- `bpy.context`, `bpy.ops`, `self.report`, `print`.
- Importing `operators/` or `ui/`.
- Business rules that could be tested without Blender (move them to `core/`).
- Keeping a datablock in a module variable.
- Deleting or renaming datablocks the stage did not create.

## Checklist

- [ ] Header saying what the service does
- [ ] No `bpy.context` and no `bpy.ops`
- [ ] Idempotent wherever the name promises it (`ensure_*`)
- [ ] Output marked with the stage contract
- [ ] Large meshes: see `performance.md`
