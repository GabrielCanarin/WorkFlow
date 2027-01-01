# ADR 0014: Settings that fine-tune the retopology before it is made

- **Status:** Accepted
- **Date:** 2026-12-23

## Context

The bumps of the original always stayed on the new mesh (ADR 0010), and it came without any hard edge marked, which was work left for every mesh.

## Decision

- **Settings** is the first of the three tabs, beside Heat Map and Flow, and the one that is open at first. It works by itself: nothing has to be marked on the model, and all it shows there is the tint of the mirror (ADR 0011). Both settings are off at first, so whoever never opens the tab loses nothing.
- **Smooth** is up to 10 rounds of Taubin smoothing on the finished quads, which takes the bumps out without shrinking the mesh, and the vertices on a border, and those where the mesh turns sharply, stay in place.
- **Hard Edges** is one switch, off at first. It marks the corners sharp, for the shading, and creased, for the Subdivision modifier (`services/hard_edges.py`). A line of edges is marked whole when a quarter of it turns more than the **Angle** and the rest at least half as much, and short loose bits are left out.
- The creases that guide the quads and the tears to close are found by the add-on alone, as in ADR 0010, and have no control here.

The same change made the steps behind the panel sturdier:

- When the engine leaves out a strip, which shows as a longer border, the edges around it are let go, the hollow ones first, and the flow is traced again, but only if those edges run along at least half of the gaps: tracing takes as long the second time. What is open at the end is filled, if a quad fits in it (`surface_gaps.py`).
- Tracing may leave a patch with two corners, or the same one twice, and the engine stops at it. It gets the missing ones as far from the others as its border allows (`core/patches.py`).
- The smoothing at the end of the engine pulls the rows between two close lines across them, so the quads are taken before it and squared by the add-on alone (`surface_squares.py`), in 30 rounds instead of 8. `alpha` in `quad_engine/setup.txt` went from 0.005 to 0.05, which keeps the rows between two lines straighter. Each quad is split along the diagonal that is closer to the surface, so what crosses a corner does not look like a notch.
- The size the engine gives a patch is the mean over its area, since small triangles would count too much otherwise. It is asked for less difference than it should make, because the flow already brings the rest. Since ADR 0016 the engine gets no sizes and this is gone.
- With a mirror only the side that is kept is thinned, with a little to spare.

## Alternatives considered

### Show the creases, choose how many guide the quads and erase the unwanted ones

- **Pros:** the user sees what the quads will follow before waiting for them.
- **Cons:** it was built, tried on real models and taken out. The lines ended where they should not, joined others and went on over flat ground. A model has far more creases than the quads need, and the ones a person means are not the ones a rule finds. Following more of them also made the mesh worse: a helmet had 1.27% of irregular vertices and 7.9% of slanted quads, against 0.75% and 4.1% with only the few long ones.
- **Why not:** the search finds enough to guide the quads, not enough to be shown. Where a guide is missing, the Flow tab draws one.

### A slider for the largest hole to close

- **Pros:** a dress full of tunnels could close more of them, and a piece with small openings keep them all.
- **Cons:** it was built and taken out. Nothing on the screen says which holes it is about, so nobody can tell where to put it.
- **Why not:** a setting without something to look at is a guess. The loop of 8 quads that ADR 0010 closes suits most meshes.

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
- **Positive:** a bumpy surface and one with corners each have a control that answers for it.
- **Negative:** the angle of the hard edges is not live: changing it asks for a new mesh.

## How to undo

Remove `services/hard_edges.py`, `services/surface_smooth.py`, `services/surface_gaps.py` with the `release` step, the `SETTINGS` tab and its properties, and the `smooth` parameters.
