# ADR 0010: Retopology in a panel, its geometry in a background Blender

- **Status:** Accepted
- **Date:** 2026-12-22

## Context

ADR 0009 brought the engine that turns triangles into quads. This one decides how a user reaches it. Two things make retopology different from the other steps:

- It is a conversation with the mesh. The steps to come (mirror, painted quad size, drawn flows) happen on the model itself, in the 3D view, and it is useful on meshes the canvas never made.
- Its input is large. A refined mesh has a million faces. Thinning it for the engine takes 5 to 10 seconds and laying the quads back on it about 2, and Blender's data may only be touched from the main thread, so the window would freeze.

## Decision

- Retopology is a panel in the `WorkFlow` tab of the 3D view, not a card. ADR 0008 expected new steps to be cards; this one is the exception. A card may open the panel later.
- It works on one selected mesh at a time and refuses a larger selection.
- The settings live on the object (`Object.wf_create_retopology`), so each piece keeps its own and they are saved in the `.blend`.
- The original is only hidden. The new mesh goes to the `Low Poly` collection, marked `wf_stage = "retopology"`, and each points at the other. Generating again, from either of them, starts from the original and replaces the last result. A copy the user made of a result is theirs and stays.
- `geometry_worker.py` runs in a second Blender, in the background and with factory settings, for the two heavy steps. They exchange `.npz` files in a folder of the run, deleted at the end. The user's Blender only reads the mesh and adds the result.
- The mesh is measured as it stands in the scene, with modifiers and scale, then centred and brought to one unit, so tiny and huge models behave alike.
- After the engine, every vertex goes to the nearest point of the original and folded quads are opened (`services/surface_fit.py`).
- Two changes to the engine go past the rule of ADR 0009, which accepts a speed change only with identical output. The working surface has exactly the number of triangles asked for, because the engine's own estimate asked for over a million on clothes. It is refined in 5 rounds instead of 15, which halves that step; on four real models the distance to the original and the irregular vertices stayed the same, with no pattern in the folded quads.
- Sharp edges are not detected on their own. Angles over 40 degrees were tried as constraints on real models: carved detail such as wood grain broke the flow and the meshes came out worse.

## Alternatives considered

### A card on the canvas

- **Pros:** the same place as every other step.
- **Cons:** painting and drawing on the model from a node editor means looking at one window and working in another; meshes from elsewhere would need a card of their own.
- **Why not:** the work happens in the 3D view.

### The heavy steps in the user's Blender

- **Pros:** no second process, one or two seconds less.
- **Cons:** the window freezes for up to 10 seconds, and Cancel has to wait.
- **Why not:** Blender staying usable is a promise of the plugin.

### Do nothing

The engine ships in the zip with no way to use it.

## Consequences

- **Positive:** Blender stays free; Cancel is immediate; a crash in the geometry never reaches the user's file.
- **Negative:** each run starts Blender twice, which costs a few seconds and the memory of a second copy of the mesh; edges do not follow every rim until the user can draw them.

## How to revert

Remove `ui/retopology_panel.py`, the two retopology operators, `services/retopology.py`, `services/surface_prep.py`, `services/surface_fit.py`, `runtime/retopology.py` and `geometry_worker.py`.
