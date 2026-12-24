# ADR 0016: Clean the mesh, start with many quads and take out the ones the shape does not need

- **Status:** Accepted
- **Date:** 2026-12-24

## Context

The engine makes quads of about the same size and sees no detail smaller than one. Asked for 12,000, it covered plain walls with quads they did not need. Asked for the 2,500 a helmet deserves, it lost the second edge of the metal sheets and left teeth along the visor.

The meshes that come from the AI also have tears, crumbs and surfaces laid over each other. The engine follows them all.

## Decision

- **Clean** (`services/surface_clean.py`). The mesh goes through voxels: grown by half a quad and shrunk again, which closes the tears and joins what overlaps. Every place is then pulled back to the original wherever both face the same way, so scratches and corners stay. The voxel is a fifth of a quad. Growing always comes first: shrinking first opens holes in thin metal. A sheet, with long open borders, has no inside to fill and is left as it is.
- **Start dense**. The engine always gets at least 12,000 quads to make (`dense_quads` in `core/quads.py`), whatever the user asks for. Moving the Quads slider and generating again starts from the same prepared surface.
- **Take quads out** (`services/surface_coarse.py`) until the number asked for is left, the cheapest first. What a change costs is the shape it loses, measured by the planes each vertex stands for (quadric error), plus a little for long edges. Every way leaves only quads (`services/surface_rows.py`):
  - a whole row closes, also where it crosses itself;
  - one lap is cut out of a row that winds around a limb, which could not be closed whole;
  - three rows become one along a stretch, which is how the quads go from small to large;
  - one quad closes across its corners, or an edge turns, where that removes irregular vertices.
- The heat map still counts: its sizes are the weight of the shape at each vertex.
- Between rounds the vertices move between their neighbours as far as the shape lets them, and a move that folds a quad is taken back.
- It stops early when the next quad would cost too much shape. A torn dress asked for 2,500 quads keeps about 8,000, instead of falling apart.
- The surface the flow is drawn on is softened with Taubin smoothing, so thin walls no longer shrink.
- Quads is 2,500 by default.
- The heat map is read from the clean mesh, beside the engine. The background Blender uses one thread for its vectors, which made the flow twice as fast: they are too short to share.

## Alternatives considered

### Ask the engine for few quads with stronger sizes

- **Pros:** no new step.
- **Cons:** it cuts the surface in patches before it knows the sizes, and a rim thinner than a quad is gone by then.
- **Why not:** it is what lost the edges of the visor.

### Decimate to triangles and pair them

- **Pros:** Blender has both.
- **Cons:** the edges run in every direction, so the mesh does not bend well.
- **Why not:** the flow is the reason to do a retopology.

### Blender's Voxel Remesh as it is

- **Pros:** one modifier.
- **Cons:** it rounds every corner and scratch by a voxel, and does not close a tear wider than one.
- **Why not:** the detail has to survive the cleaning.

### Wider voxels, to fill the holes of a torn cloth

- **Pros:** fewer tunnels.
- **Cons:** at three times the reach a dress still had 38 of its 72 tunnels, and locks of hair stuck together.
- **Why not:** a hole that large is missing cloth, not a tear.

## Consequences

- **Positive:** a helmet of 1 million triangles comes out with 2,500 quads, both edges of each sheet and 3.4% of irregular vertices, in 43 seconds on 4 cores. A sword, a shield, a body, a head, a staff, a lantern, a boot, a hat and a belt come out closed, with no folded quad.
- **Positive:** the quads of a plain wall are several times larger than those of a rim.
- **Negative:** pieces with much relief take longer: a boot takes 79 seconds.
- **Negative:** a share of irregular vertices is the price of changing size: 3% to 6% on plain pieces, 10% to 16% on a boot or an engraved belt.
- **Negative:** hair in thin locks, feathers and torn cloth still need more quads and hand work.

## How to undo

Remove the `clean` step and the `coarsened` call from `geometry_worker.py`, pass the quads asked for in place of `dense_quads`, and set the default back to 12,000.
