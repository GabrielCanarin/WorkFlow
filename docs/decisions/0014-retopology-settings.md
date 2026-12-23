# ADR 0014: Settings that fine-tune the retopology before it is made

- **Status:** Accepted
- **Date:** 2026-12-23

## Context

How large a tear is and whether the bumps stay were fixed numbers (ADR 0010), and nobody could tell the quads not to follow a crease. They suit most meshes, not all: a dress kept tunnels that nobody wants, and a scratch on a helmet guided the quads as much as its corners do. The new mesh also came without any hard edge marked, which was work left for every mesh.

## Decision

- **Settings** is a third tab beside Heat Map and Flow. It works by itself: nothing has to be marked on the model. Half way suits most meshes, so whoever never opens the tab loses nothing.
- The quads follow **every crease**, and the tab shows them as orange lines over the model. A click on one takes it away, with its reflections, and another click brings it back (`crease_eraser.py`). What was erased is saved on the original as a line, beside the drawn ones, and a crease counts as erased when most of it runs along such a line (`services/erased_creases.py`), so it stays erased when the number of quads changes.
- **Close Holes** goes up to 32 quads around, with 8 half way. **Smooth** is up to 10 rounds of Taubin smoothing on the finished quads, which takes the bumps out without shrinking the mesh, and the vertices on a border stay in place.
- **Hard Edges** is one switch, off at first. It marks the corners sharp, for the shading, and creased, for the Subdivision modifier (`services/hard_edges.py`). A line of edges is marked whole when a quarter of it turns more than the **Angle** and the rest at least half as much, and short loose bits are left out.
- A crease is looked for on a mesh with 2.5 times the triangles the engine gets, with a blur of a third of a quad (`surface_bends.py`): on less, two close corners are one bump with a line in its middle. Bends are carried around a corner instead of averaged across it, so a perfectly sharp one counts whole. A line has to bend about twice as much as what is around it. A mesh of few large triangles is split first (`surface_split.py`).
- Pieces of a line are joined over a gap only if they point at each other and, past 0.7 quads, if the surface bends all the way between them. A scratch keeps its own line and does not reach for a corner beside it. Pieces crowded by others that run the same way are the grain of wood or cloth and are left out before anything is joined.
- Both of two close corners get a line, down to 0.4 quads apart, and the quads between them are as small as they have to be. The heat map says where quads can be saved, not how large each one is. The engine used to leave such a strip out, as a hole, because it had no triangle inside it to walk through: the surface is refined there before the flow is designed (`surface_narrow.py`). When a strip is still lost, which shows as a longer border, the edges around it are let go, the hollow ones first, and the flow is traced again, but only if those edges run along at least half of the gaps: tracing takes as long the second time. What is open at the end is filled (`surface_gaps.py`).
- Once the lines take 15% of the quads, as on a wing full of feathers, the less important ones need 1.4 quads of room. Without that the wing had 40% of its quads on lines, took half as long again and came out worse. When the engine still gives up on a knot of lines, the flow is designed again with every crease 1.4 quads apart, then 3 (`_ROOMS` in `runtime/retopology.py`).
- Tracing may leave a patch with two corners, or the same one twice, and the engine stops at it. It gets the missing ones as far from the others as its border allows (`core/patches.py`).
- The smoothing at the end of the engine pulls the rows between two close lines across them, so the quads are taken before it and squared by the add-on alone (`surface_squares.py`). A vertex made on a crease stays on that crease while it is laid on the original (`surface_tracks.py`), unless its quads fold there.
- The size the engine gives a patch is the mean over its area, since the refined strips would count too much by triangle.
- While the tab is open the creases are drawn over the model, with their reflections. A background job thins the mesh and finds them (`crease_reader.py`). Another number of quads, mirror or hole size asks for another mesh: the reader waits until the setting stops changing. The next retopology starts from the mesh and the creases found there, so the wait is not lost, and generating cancels a reading that is not over. With a mirror only the side that is kept is thinned, with a little to spare. The lines of one colour are one batch that stays on the graphics card (`ui/strokes.py`): a wing has 300 of them, and sending each one in every frame made the view drag.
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

### A slider for how much a surface bends to be a crease

- **Pros:** one control for the whole model.
- **Cons:** it was built first. Raising it for one missing corner brought in every scratch, and lowering it for one scratch lost corners.
- **Why not:** what is unwanted is one line in one place, and pointing at it is easier.

### One line for two corners closer than 1.4 quads

- **Pros:** quads of one size and nothing to refine.
- **Cons:** it was built first. The shape shows two corners and the lines showed one.
- **Why not:** small quads there are what a person would make.

### Sharp and Crease as two switches, and a slider for the loops

- **Pros:** each mark can be left out, and spirals can be fought by hand.
- **Cons:** the names say nothing to who does not know them already, and half way was the best place for the loops on every mesh tried.
- **Why not:** a crease changes nothing until there is a Subdivision modifier, so marking both costs nothing. Fewer controls, each with one visible effect.

### More sliders

The weights of the engine, the rounds that square the quads and the softness of the flow have one best value for every mesh tried, so they stay fixed. With close lines in the flow two of them moved: `alpha` in `quad_engine/setup.txt` from 0.005 to 0.05, which keeps the rows between two lines straighter, and the squaring rounds from 8 to 30.

## Consequences

- On 4 cores, the creases of a helmet of 1 million triangles show up about 15 seconds after the tab is opened for the first time, and that is work the next retopology does not repeat. The whole run takes 61 to 68 seconds from nothing on four real models, all closed and without folded quads. A wing of feathers takes about 3 minutes and a torn dress 2 and a half, mostly in the engine.
- **Negative:** on those two the quads are still uneven: one vertex in eight of the wing is irregular and one in four of the dress, with or without its creases.
- **Positive:** a grainy surface, a torn one and a bumpy one each have a control that answers for it.
- **Negative:** the angle of the hard edges is not live: changing it asks for a new mesh. The mesh the heat map was read from is too light to find creases on, so the first run thins the original again.

## How to undo

Remove `core/tuning.py`, `crease_reader.py`, `crease_eraser.py` with its two operators, `services/erased_creases.py`, `services/hard_edges.py`, `services/surface_smooth.py`, `services/surface_gaps.py` with the `release` step and `ui/crease_view.py`, the `SETTINGS` tab and its properties, `find_shape` in `runtime/retopology.py`, `crease_job` in `state.py` and the `tuning` and `erased` parameters. `surface_narrow.py` and `surface_tracks.py` can stay without the tab.
