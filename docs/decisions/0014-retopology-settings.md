# ADR 0014: Settings that fine-tune the retopology before it is made

- **Status:** Accepted
- **Date:** 2026-12-23

## Context

How far a surface must bend to be a crease, how many loops close, how large a tear is and whether the bumps stay were fixed numbers (ADR 0010). They suit most meshes, not all: the grain of a wooden shield came out as creases, and a dress kept tunnels that nobody wants. The new mesh also came without any hard edge marked, which was work left for every mesh.

## Decision

- **Settings** is a third tab beside Heat Map and Flow. Everything in it is automatic: nothing is marked on the model. Half way is what the plugin did before, so whoever never opens the tab loses nothing.
- **Creases** divides or multiplies by up to 3 how much the surface must bend to guide the quads, in steps of 10%. **Loops** does the same, up to 2, with the room left between closed loops. At 0% there are none. **Close Holes** goes up to 32 quads around, with 8 half way. **Smooth** is up to 10 rounds of Taubin smoothing on the finished quads, which takes the bumps out without shrinking the mesh, and the vertices on a border stay in place.
- **Hard Edges** has two switches, off at first: **Sharp** marks for the shading the edges that turn more than the **Angle**, **Crease** marks them for the Subdivision modifier. They apply when the quads are made (`services/hard_edges.py`).
- While the tab is open the creases are drawn over the model, with their reflections. A background job rebuilds the surface once and finds the lines of all the steps of the slider (`crease_reader.py`), so moving it only changes which ones are drawn. Another number of quads, mirror or hole size asks for another surface: the reader waits until the setting stops changing. The next retopology starts from the surface found there, so the wait is not lost, and generating cancels a reading that is not over.
- The numbers of each step live in `core/tuning.py`, and `Tuning` goes with the job.

## Alternatives considered

### A tab to inspect the finished mesh

- **Pros:** shows where the shape was lost.
- **Cons:** the choices come after the wait, and it is one more screen to learn.
- **Why not:** what helps is to choose before the quads are made.

### Mark the edges on the model by hand

- **Pros:** exact.
- **Cons:** work on a mesh of a million triangles.
- **Why not:** the Flow tab already draws a guide where one is missing.

### Find the creases again at every move of the slider

- **Pros:** no steps.
- **Cons:** 0.3 to 1 second for each move, in the background Blender.
- **Why not:** the lines have to follow the slider at once.

### More sliders

The weights of the engine, the rounds that square the quads and the softness of the flow were tried on the same meshes and changed almost nothing, or only for the worse. They stay fixed.

## Consequences

- A shield of 1 million triangles, 4 cores: the creases show up about 35 seconds after the tab is opened for the first time. Finding the lines takes 4 of them, and the rest is work the next retopology does not repeat.
- **Positive:** a grainy surface, a torn one and a bumpy one each have a control that answers for it.
- **Negative:** the angle of the hard edges is not live: changing it asks for a new mesh. Turning Loops down lets the rows wind into spirals, and turning it up adds irregular vertices.

## How to undo

Remove `core/tuning.py`, `crease_reader.py`, `services/hard_edges.py`, `services/surface_smooth.py` and `ui/crease_view.py`, the `SETTINGS` tab and its properties, `find_creases` in `runtime/retopology.py`, the `creases` step of `geometry_worker.py`, `crease_job` in `state.py` and the `tuning` parameters.
