# ADR 0014: Settings that fine-tune the retopology before it is made

- **Status:** Accepted
- **Date:** 2026-12-23

## Context

How large a tear is and whether the bumps stay were fixed numbers (ADR 0010). They suit most meshes, not all: a dress kept tunnels that nobody wants. The new mesh also came without any hard edge marked, which was work left for every mesh.

## Decision

- **Settings** is a third tab beside Heat Map and Flow. It works by itself: nothing has to be marked on the model, and it draws nothing over it. Half way suits most meshes, so whoever never opens the tab loses nothing.
- **Close Holes** goes up to 32 quads around, with 8 half way. **Smooth** is up to 10 rounds of Taubin smoothing on the finished quads, which takes the bumps out without shrinking the mesh, and the vertices on a border stay in place.
- **Hard Edges** is one switch, off at first. It marks the corners sharp, for the shading, and creased, for the Subdivision modifier (`services/hard_edges.py`). A line of edges is marked whole when a quarter of it turns more than the **Angle** and the rest at least half as much, and short loose bits are left out.
- The creases that guide the quads are found by the add-on alone, as in ADR 0010, and have no control here.
- The numbers of each step live in `core/tuning.py`, and `Tuning` goes with the job.

The same change made the steps behind the panel sturdier:

- When the engine leaves out a strip, which shows as a longer border, the edges around it are let go, the hollow ones first, and the flow is traced again, but only if those edges run along at least half of the gaps: tracing takes as long the second time. What is open at the end is filled, if a quad fits in it (`surface_gaps.py`).
- Tracing may leave a patch with two corners, or the same one twice, and the engine stops at it. It gets the missing ones as far from the others as its border allows (`core/patches.py`).
- The smoothing at the end of the engine pulls the rows between two close lines across them, so the quads are taken before it and squared by the add-on alone (`surface_squares.py`), in 30 rounds instead of 8. `alpha` in `quad_engine/setup.txt` went from 0.005 to 0.05, which keeps the rows between two lines straighter. Each quad is split along the diagonal that is closer to the surface, so what crosses a corner does not look like a notch.
- The size the engine gives a patch is the mean over its area, since small triangles would count too much otherwise. It is asked for less difference than it should make, because the flow already brings the rest.
- With a mirror only the side that is kept is thinned, with a little to spare.

## Alternatives considered

### Show the creases, choose how many guide the quads and erase the unwanted ones

- **Pros:** the user sees what the quads will follow before waiting for them.
- **Cons:** it was built, tried on real models and taken out. The lines ended where they should not, joined others and went on over flat ground. A model has far more creases than the quads need, and the ones a person means are not the ones a rule finds. Following more of them also made the mesh worse: a helmet had 1.27% of irregular vertices and 7.9% of slanted quads, against 0.75% and 4.1% with only the few long ones.
- **Why not:** the search finds enough to guide the quads, not enough to be shown. Where a guide is missing, the Flow tab draws one.

### A tab to inspect the finished mesh

- **Pros:** shows where the shape was lost.
- **Cons:** the choices come after the wait, and it is one more screen to learn.
- **Why not:** what helps is to choose before the quads are made.

### Mark the edges on the model by hand

- **Pros:** exact.
- **Cons:** work on a mesh of a million triangles.
- **Why not:** the Flow tab already draws a guide where one is missing.

### Sharp and Crease as two switches, and a slider for the loops

- **Pros:** each mark can be left out, and spirals can be fought by hand.
- **Cons:** the names say nothing to who does not know them already, and half way was the best place for the loops on every mesh tried.
- **Why not:** a crease changes nothing until there is a Subdivision modifier, so marking both costs nothing. Fewer controls, each with one visible effect.

### More sliders

The weights of the engine, the rounds that square the quads and the softness of the flow have one best value for every mesh tried, so they stay fixed.

## Consequences

- Four real models of 1 million triangles or less take 49 to 66 seconds from the start on 4 cores, for 12,000 quads. A helmet, a shield, a body and a head come out with 0.75%, 1.86%, 1.63% and 2.99% of irregular vertices. A second run of the same mesh skips the first steps.
- **Negative:** a wing of feathers and a torn dress are still uneven: 10% and 23% of irregular vertices.
- **Negative:** the result still varies: a few hundred quads more or less can double how many slant, because the engine cuts other patches.
- **Positive:** a torn surface, a bumpy one and one with corners each have a control that answers for it.
- **Negative:** the angle of the hard edges is not live: changing it asks for a new mesh.

## How to undo

Remove `core/tuning.py`, `services/hard_edges.py`, `services/surface_smooth.py`, `services/surface_gaps.py` with the `release` step, the `SETTINGS` tab and its properties, and the `tuning` parameters.
