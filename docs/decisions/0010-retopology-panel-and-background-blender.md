# ADR 0010: Retopology in a panel, its geometry in a background Blender

- **Status:** Accepted
- **Date:** 2026-12-22

## Context

ADR 0009 brought the engine that turns triangles into quads. This one decides how a user reaches it. Two things make retopology different from the other steps:

- It is a conversation with the mesh. The steps to come (mirror, painted quad size, drawn flows) happen on the model itself, in the 3D view, and it is useful on meshes the canvas never made.
- Its input is large. A refined mesh has a million faces. Thinning it for the engine takes 5 to 10 seconds and laying the quads back on it about 2, and Blender's data may only be touched from the main thread, so the window would freeze.

## Decision

- Retopology is a panel in the `WorkFlow` tab of the 3D view, not a card. ADR 0008 expected new steps to be cards; this one is the exception. ADR 0015 adds a card for whoever has nothing to paint or draw.
- It works on one selected mesh at a time and refuses a larger selection.
- The settings live on the object (`Object.wf_create_retopology`), so each piece keeps its own and they are saved in the `.blend`.
- The original is only hidden. The new mesh goes to the `Low Poly` collection, marked `wf_stage = "retopology"`, and each points at the other. Generating again, from either of them, starts from the original and replaces the last result. A copy the user made of a result is theirs and stays.
- `geometry_worker.py` runs in a second Blender, in the background and with factory settings, for the heavy steps. They exchange `.npz` files in a folder of the run, deleted at the end. The user's Blender only reads the mesh and adds the result. Opening Blender takes about two seconds, longer than some of the steps, so one stays open for the whole run (`GeometryWorker` in `runtime/programs.py`): it reads a step per line from its standard input and answers each with a file. It ends with the run, or with the user's Blender if that one closes first.
- The mesh is measured as it stands in the scene, with modifiers and scale, then centred and brought to one unit, so tiny and huge models behave alike.
- After the engine, every vertex goes to the nearest point of the original on a wall that faces its way, and folded quads are opened (`services/surface_fit.py`). There every quad pulls its corners to the closest rectangle for 30 rounds, with the vertices of an edge moving only along it (`services/surface_squares.py`): with the first 8 the corners of a shield went from 16 to 13 degrees away from square on average, at the same distance from the original.
- Two changes to the engine go past the rule of ADR 0009, which accepts a speed change only with identical output. The working surface has exactly the number of triangles asked for, because the engine's own estimate asked for over a million on clothes. It is refined in 5 rounds instead of 15, which halves that step; on four real models the distance to the original and the irregular vertices stayed the same, with no pattern in the folded quads.
- The add-on draws the flow and the engine follows it. Left alone, the engine wound its loops into spirals, ran across creases and put irregular vertices around every dent and tear of an AI mesh. Between the two steps of the engine, `services/surface_flow.py`:
  1. finds the creases and corners as long lines, joined over short gaps, with room for whole quads between them (`surface_lines.py`);
  2. solves the direction of the quads on a softened copy of the surface, because a dent smaller than a quad only adds irregular vertices (`surface_field.py`). The quads are carried back to the real surface at the end;
  3. walks that direction, and where a loop comes back almost to its start holds one ring closed, so the loops beside it close too (`surface_rings.py`);
  4. moves vertices onto the lines and the rings so that they are edges of the mesh, which the engine must keep (`surface_chains.py`).
- Before that the mesh is made a proper surface (`surface_repair.py`): every triangle faces the same side as its neighbours, and walls that share one edge are told apart.
- Tears smaller than two quads across are closed first (`surface_tears.py`): the shortest loop around each one is cut and both sides are capped. A loop around material, such as a handle, is left alone. Larger openings are part of the model.

## Alternatives considered

### A card on the canvas

- **Pros:** the same place as every other step.
- **Cons:** painting and drawing on the model from a node editor means looking at one window and working in another; meshes from elsewhere would need a card of their own.
- **Why not:** the work happens in the 3D view.

### The heavy steps in the user's Blender

- **Pros:** no second process, one or two seconds less.
- **Cons:** the window freezes for up to 10 seconds, and Cancel has to wait.
- **Why not:** Blender staying usable is a promise of the plugin.

### Creases from the angle between two triangles

- **Pros:** the engine has it built in.
- **Cons:** tried at 40 degrees on real models: carved detail such as wood grain broke the flow and the meshes came out worse. It sees two triangles, not a line that goes somewhere.
- **Why not:** lines measured over a few quads find the corner and skip the grain.

### Closing tears with a voxel surface

- **Pros:** one Blender operation.
- **Cons:** it also closes the slits between fingers, straps and feathers, and rounds every corner.
- **Why not:** it changes the shape.

### Do nothing

The engine ships in the zip with no way to use it.

## Consequences

- **Positive:** Blender stays free; Cancel is immediate; a crash in the geometry never reaches the user's file.
- **Negative:** each run opens a second Blender, and a third one beside it when the heat map has to be read, which takes the memory of more copies of the mesh; a crease shorter than about ten quads is not followed unless the user draws a line there; the edge of a perfectly sharp corner comes out as a narrow chamfer, because the first step of the engine rounds it before the lines are drawn. Telling that step where the sharp edges are fixed a cube and nearly doubled the irregular vertices of the dress.

## How to revert

Remove `ui/retopology_panel.py`, the two retopology operators, `services/retopology.py`, the `services/surface_*.py` modules, `services/polylines.py`, `runtime/retopology.py`, `runtime/programs.py`, `services/retopology_steps.py` and `geometry_worker.py`.
