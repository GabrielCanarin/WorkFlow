# ADR 0014: Settings that fine-tune the retopology before it is made

- **Status:** Accepted
- **Date:** 2026-12-23

## Context

How far a surface must bend to be a crease, how large a tear is and whether the bumps stay were fixed numbers (ADR 0010). They suit most meshes, not all: the grain of a wooden shield came out as creases, and a dress kept tunnels that nobody wants. The new mesh also came without any hard edge marked, which was work left for every mesh.

## Decision

- **Settings** is a third tab beside Heat Map and Flow. Everything in it is automatic: nothing is marked on the model. Half way suits most meshes, so whoever never opens the tab loses nothing.
- **Follow Creases** divides or multiplies by up to 3 how much the surface must bend to guide the quads, in steps of 10%. At 0% there are none. **Close Holes** goes up to 32 quads around, with 8 half way. **Smooth** is up to 10 rounds of Taubin smoothing on the finished quads, which takes the bumps out without shrinking the mesh, and the vertices on a border stay in place.
- **Hard Edges** is one switch, off at first. It marks the corners sharp, for the shading, and creased, for the Subdivision modifier (`services/hard_edges.py`). A line of edges is marked whole when a quarter of it turns more than the **Angle** and the rest at least half as much, and short loose bits are left out.
- A crease is looked for on the thinned mesh, before the engine rounds its corners, with a blur of under a quad (`surface_bends.py`): farther would put one line in the middle of two close corners. Bends are carried around a corner instead of averaged across it, so a perfectly sharp one counts whole. A line has to bend about twice as much as what is around it, which tells a corner from the grain of wood. A mesh of few large triangles is split first (`surface_split.py`).
- Two lines keep 1.4 quads between them. Closer than that the engine finds no way across and leaves the strip out, as a hole. When it still happens, which shows as a longer border, the edges around the strip are let go, the hollow ones first, and the flow is traced again; what is open at the end is filled (`surface_gaps.py`).
- While the tab is open the creases are drawn over the model, with their reflections. A background job thins the mesh once and finds the lines of all the steps of the slider (`crease_reader.py`), so moving it only changes which ones are drawn. Another number of quads, mirror or hole size asks for another mesh: the reader waits until the setting stops changing. The next retopology starts from the mesh found there, so the wait is not lost, and generating cancels a reading that is not over.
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

### Sharp and Crease as two switches, and a slider for the loops

- **Pros:** each mark can be left out, and spirals can be fought by hand.
- **Cons:** the names say nothing to who does not know them already, and half way was the best place for the loops on every mesh tried.
- **Why not:** a crease changes nothing until there is a Subdivision modifier, so marking both costs nothing. Fewer controls, each with one visible effect.

### More sliders

The weights of the engine, the rounds that square the quads and the softness of the flow were tried on the same meshes and changed almost nothing, or only for the worse. They stay fixed.

## Consequences

- On 4 cores, the creases of a helmet of 1 million triangles show up about 26 seconds after the tab is opened for the first time, and thinning the mesh, most of that, is work the next retopology does not repeat.
- **Positive:** a grainy surface, a torn one and a bumpy one each have a control that answers for it.
- **Negative:** the angle of the hard edges is not live: changing it asks for a new mesh. Of two corners closer than 1.4 quads only one shows a line; the quads beside it fall on the other, and more quads give both a line.

## How to undo

Remove `core/tuning.py`, `crease_reader.py`, `services/hard_edges.py`, `services/surface_smooth.py`, `services/surface_gaps.py` with the `release` step and `ui/crease_view.py`, the `SETTINGS` tab and its properties, `find_creases` in `runtime/retopology.py`, the `creases` step of `geometry_worker.py`, `crease_job` in `state.py` and the `tuning` parameters.
