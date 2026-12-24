# ADR 0016: Clean the mesh, start with many quads and take out the ones the shape does not need

- **Status:** Accepted
- **Date:** 2026-12-24

## Context

The engine makes quads of about the same size and sees no detail smaller than one. Asked for 12,000, it covered plain walls with quads they did not need. Asked for the 2,500 a helmet deserves, it lost the second edge of the metal sheets and left teeth along the visor.

The meshes that come from the AI also have tears, crumbs and surfaces laid over each other. The engine follows them all.

## Decision

- **Clean** (`services/surface_clean.py`). The mesh goes through voxels: grown by half a quad and shrunk again, which closes the tears and joins what overlaps. Every place is then pulled back to the original wherever both face the same way, so scratches and corners stay. The voxel is a fifth of a quad. Growing always comes first: shrinking first opens holes in thin metal. A sheet, with long open borders, has no inside to fill and is left as it is.
- **Draw the flow only for what stays**. The flow is designed on a copy softened until no bump closer to the next than three of the final quads is left (`services/surface_soften.py`), as an artist ignores what the mesh will not show. Where the heat map asks for small quads the limit goes down, so eyes and noses still turn the flow. Every bump that turned it before cost irregular vertices: a boot had 441 in its directions and now has at most 230. The quads are carried back to the real surface afterwards.
- **Sizes only choose what to take out**. The flow and the engine make quads that are all alike. Sizes inside the flow, as in ADR 0012, put irregular vertices and slanted rows where the sizes change.
- **Start dense**. The engine gets twice the quads asked for, never less than 12,000 and never more than 40,000 unless more were asked for (`dense_quads` in `core/quads.py`). Moving the Quads slider and generating again starts from the same prepared surface.
- **Take quads out** (`services/surface_coarse.py`) until the number asked for is left, the cheapest first. What a change costs is the shape it loses, measured by the planes each vertex stands for (quadric error), plus a price for long edges. The corners of the shape weigh up to 13 times more than its walls, so the two edges of a thin sheet do not become one. Every way leaves only quads (`services/surface_rows.py`):
  - a whole row closes, also where it crosses itself;
  - one lap is cut out of a row that winds around a limb, which could not be closed whole;
  - three rows become one along a stretch, which is how the quads go from small to large;
  - one quad closes across its corners, or an edge turns, where that removes irregular vertices.
- The heat map still counts: its sizes are the weight of the shape at each vertex.
- Between rounds the vertices move between their neighbours along the surface and never into it, and a move that folds a quad is taken back.
- It stops early when the next quad would cost too much shape. A torn dress asked for 2,500 quads keeps about 7,300, instead of falling apart. It also stops within 5% of the number asked for.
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

## Measured

The reference is a body made by an artist, the base mesh of MakeHuman (13,378 quads). The others are generated meshes, 2,500 quads asked for, two or three at a time on 4 cores. A row bends by the angle between one edge and the next along it; the share is of the bends above 25 degrees.

| Piece | Quads | Irregular vertices | Mean corner off 90° | Sharp bends | Time |
|---|---|---|---|---|---|
| Body made by an artist | 13,378 | 2.4% | 12° | 6.0% | |
| Boot before the flow was softened | 2,479 | 10.9% | 16.0° | 15.6% | |
| Boot | 2,505 | 6.4% | 10.3° | 5.8% | 74 s |
| Lantern before | 2,488 | 10.7% | 15.6° | 12.1% | |
| Lantern | 2,384 | 7.8% | 11.5° | 7.4% | 45 s |
| Helmet | 2,448 | 2.0% | 8.1° | 1.8% | 39 s |
| Animal | 2,424 | 2.6% | 6.0° | 0.7% | 57 s |
| Car | 2,450 | 4.2% | 8.6° | 2.6% | 55 s |

The animal and the car are simple shapes made for the test.

## Consequences

- **Positive:** the rows of whole pieces run about as straight, and the quads are about as square, as in the mesh of the artist.
- **Positive:** both edges of each metal sheet stay, and the number asked for is respected on every whole piece.
- **Negative:** at 2,500 quads a boot, a lantern, a staff and a hat have 6% to 8% of irregular vertices and an engraved belt 11%. The boot goes down to about 3% with 4,000.
- **Negative:** relief finer than three quads does not guide the rows, only the places of the vertices.
- **Negative:** hair in thin locks, feathers and cloth torn by the AI still come out uneven, with more quads than asked for.

## How to undo

Remove the `clean` step and the `coarsened` call from `geometry_worker.py`, pass the quads asked for in place of `dense_quads`, and set the default back to 12,000.
