# ADR 0011: Mirror by making one part of the mesh

- **Status:** Accepted
- **Date:** 2026-12-22

## Context

Characters, weapons and vehicles are mostly symmetric, and an animated mesh needs both sides to be identical: weights and shape keys are copied from one to the other. A mesh made by AI is only roughly symmetric, its middle is seldom exactly at its origin, and the engine gives each side its own layout.

## Decision

- The mesh is mirrored across X, Y and Z, in any combination, in the axes of its object. Only the part on one side of every plane goes through the engine. Its reflections are joined to it at the end, with one shared row of vertices on each plane, so the result is one closed mesh and no modifier is left to apply.
- `services/symmetry.py` compares the mesh with its own reflection at 20,000 even places, finds where the middle really is and says how much of it matches. An axis turns on by itself the first time, when 90% of the mesh matches within 1.5% of its size. After that the choice is the user's. A new origin, an applied transform or an edit moves the vertices, so the middle is found again, and only an axis that stopped or started to mirror changes by itself. On ten real pieces the ones a person would call symmetric scored 93% or more and the others 80% or less.
- Drawing a panel may not change data, so the panel asks and a timer (`sides_check.py`) compares the sides right after. It runs only for a mesh the panel shows, never for every mesh the user clicks on.
- Under each axis that is on, **Keep** shows the sign of the side that is kept, and a click changes it. At first it is `+X`, `-Y` (the front of a model in Blender) and `+Z`. `ui/mirror_view.py` tints that part of the model, faintly, in the mixed colours of the axes, with a fine line where it is divided. The tint is for choosing the mirror, so it shows beside Settings, the tab that opens first, and leaves the model clean in the other two. There the line stays while the strokes of the tab are reflected (ADRs 0012 and 0013). Both show only while the `WorkFlow` tab is open (a click on it folds the sidebar down to the names of the tabs, which counts as closed although Blender still calls it the active one), and the eye beside the axes hides it without turning the mirror off. The mesh is read once and stays on the graphics card, because a million triangles cannot be sent again on every redraw: `_surface` and `_views` in that file are caches of the drawing, cleared in `unregister`, and hold no datablock.
- The surface is repaired and its tears closed before it is cut (`surface_mirror.py`), so nothing mistakes the cut for a hole. Softening and measuring the bends see the reflected surface past the seam. The seam counts as a crease and as a ring: no other runs beside it.
- The engine is told to keep every open border. It used to wear them away while rebuilding the surface, which also put 61 irregular vertices on an open cylinder that now has none.

## Alternatives considered

### Rebuild the whole mesh and average both sides

- **Pros:** details that exist on one side only are blended instead of lost.
- **Cons:** the layouts of the two sides differ, so there is no pair of vertices to average.
- **Why not:** it cannot give identical sides.

### Add a Mirror modifier to the part

- **Pros:** simple, and the user could still edit one side.
- **Cons:** the result is not finished, and three axes need the modifier set up with care.
- **Why not:** the button promises a mesh that is ready to use.

## Consequences

- **Positive:** both sides are identical, and half the surface takes about half the time: 41 s instead of 71 s on a sword and 60 s instead of 131 s on a dress, on 4 cores.
- **Negative:** what exists on one side only is lost, or appears on both.

## How to undo

Remove `core/mirror.py`, `services/symmetry.py`, `services/surface_mirror.py`, `sides_check.py` and `ui/mirror_view.py`, `operators/flip_mirror.py`, the mirror properties and the panel rows, and the seam parameters in `surface_flow.py`, `surface_lines.py` and `surface_fit.py`.
