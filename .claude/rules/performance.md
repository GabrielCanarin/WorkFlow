---
paths:
  - "addons/*/services/**/*.py"
  - "addons/*/core/**/*.py"
---

# Rule: Performance

The input asset may have millions of polygons. Code is clean **and** fast from the start; optimization beyond this only with measurements.

## Required standard

- Read and write attributes in bulk with `foreach_get`/`foreach_set` and `numpy` buffers (`numpy` ships with Blender), never a Python loop over `mesh.vertices`.
- Topology edits with `bmesh`: `bm = bmesh.new()`, `bm.from_mesh(mesh)`, operate, `bm.to_mesh(mesh)`, `bm.free()` inside a `try/finally`.
- Evaluated meshes (with modifiers) through `obj.evaluated_get(depsgraph)` and `to_mesh()`, released with `to_mesh_clear()`.
- Look a datablock up once and reuse the variable; `bpy.data.objects["Name"]` inside a loop is a linear search.
- Long operations (more than ~1 s) show progress with `context.window_manager.progress_begin/update/end` in the operator.
- After changing a mesh through data, call `mesh.update()` once at the end, not on every step.
- Measure before optimizing: `time.perf_counter` in a marked test or `cProfile`; record the gain in the PR.

## Canonical example

```python
def vertex_positions(mesh: bpy.types.Mesh) -> numpy.ndarray:
    positions = numpy.empty(len(mesh.vertices) * 3, dtype=numpy.float32)
    mesh.vertices.foreach_get("co", positions)
    return positions.reshape(-1, 3)
```

## Prohibited

- `bpy.ops` in a loop (every call redraws and pushes an undo step).
- `for vertex in mesh.vertices: vertex.co = ...` on meshes of unknown size.
- `bmesh` without `free()`.
- A global mesh or datablock cache "to make it fast".

## Checklist

- [ ] No per-vertex/per-face Python loop on paths that receive user meshes
- [ ] `bmesh` and `to_mesh` released
- [ ] Test with a large generated mesh (e.g. a 500×500 grid) when the stage processes geometry
