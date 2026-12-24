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
- **Reweave** (`services/surface_reweave.py`), once the quads are few. The ones around some irregular vertices are replaced, inside the same outline, by the filling with the fewest: none in a rectangle, one in a triangle or a pentagon, two in what a single cut makes of those (`core/quad_fillings.py`). It is the cavity remeshing of [Reberol et al.](https://arxiv.org/abs/2103.04652) with patterns found by counting. A filling is refused when it leaves the surface by more than a quarter of a quad, cuts off a point, or slants the quads.
- **Auto** is how many quads there are by default (`services/surface_needs.py`). A curved surface needs quads as it bends, so the number is 150 times the bend, summed over the area and divided by the root of the area, between 1,000 and 6,000. Bumps under four of the dense quads do not count: they are for the normal map. A helmet comes to 2,300 and a lantern to 5,600. Where the user drew lines there are more, for the rows beside them (ADR 0013). The number is typed instead when Auto is off.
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

### One number of quads for every mesh

- **Pros:** nothing to measure.
- **Cons:** 2,500 are enough for a helmet, and on a lantern or an engraved belt they leave no straight row between two details.
- **Why not:** it is what made the complex meshes look poor.

## Measured

The reference is a body made by an artist, the base mesh of MakeHuman. The others are generated meshes, three at a time on 4 cores. A sharp bend is one of more than 25 degrees between an edge and the next along a row.

| Piece | Quads | Irregular vertices | Mean corner off 90° | Sharp bends | With 2,500 quads and no reweave |
|---|---|---|---|---|---|
| Body made by an artist | 13,378 | 2.4% | 12° | 6.0% | |
| Helmet | 2,354 | 1.2% | 7.5° | 1.5% | 2.0% irregular |
| Head | 2,048 | 2.3% | 6.7° | 1.8% | 3.6% |
| Shield | 2,912 | 1.1% | 4.7° | 0.5% | 1.6% |
| Car | 3,188 | 3.1% | 6.7° | 2.1% | 4.2% |
| Hat | 3,233 | 3.8% | 13.8° | 3.4% | 6.5% |
| Body | 3,732 | 2.7% | 5.7° | 0.6% | 4.1% |
| Boot | 3,785 | 4.4% | 9.4° | 4.1% | 6.4% |
| Sword | 3,815 | 1.6% | 4.1° | 0.6% | 3.4% |
| Lantern | 5,266 | 3.9% | 10.3° | 3.6% | 7.8% |
| Belt | 5,787 | 5.4% | 9.7° | 3.9% | 10.9% |
| Staff | 5,902 | 3.2% | 9.6° | 1.4% | 8.0% |

The car is a simple shape made for the test. At the same number of quads the reweave takes out about one irregular vertex in six: 5.2% to 4.4% on the boot, 6.9% to 5.4% on the belt. It takes 7 seconds on the boot and 14 on the belt.

## Consequences

- **Positive:** the rows of every whole piece bend less than those of the artist, and both edges of each metal sheet stay.
- **Positive:** a plain mesh gets few quads and a complex one the ones it needs, with nothing to set.
- **Negative:** a thin wire bends everywhere, so a necklace gets the most there are, 6,000.
- **Negative:** relief finer than three quads does not guide the rows, only the places of the vertices.
- **Negative:** a dress and a bust torn by the AI still come out uneven, with 15% to 17% of irregular vertices and open borders. The engine leaves a few edges shared by more than two quads there. Hair in thin locks and feathers are also uneven.

## How to undo

Remove the `clean` step and the `coarsened` call from `geometry_worker.py`, turn `auto_quads` off by default, pass the quads asked for in place of `dense_quads`, and set the default back to 12,000.
