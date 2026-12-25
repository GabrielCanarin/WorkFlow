# ADR 0016: Clean the mesh, start with many quads and take out the ones the shape does not need

- **Status:** Accepted
- **Date:** 2026-12-24

## Context

The engine makes quads of about the same size and sees no detail smaller than one. Asked for 12,000, it covered plain walls with quads they did not need. Asked for the 2,500 a helmet deserves, it lost the second edge of the metal sheets and left teeth along the visor.

The meshes that come from the AI also have tears, crumbs and surfaces laid over each other. The engine follows them all.

## Decision

- **Clean** (`services/surface_clean.py`). The mesh goes through voxels: grown by half a quad and shrunk again, which closes the tears and joins what overlaps. Every place is then pulled back to the original wherever both face the same way, so scratches and corners stay. The voxel is a quarter of a quad, counting 12,000 fewer quads than the engine makes and never fewer than 12,000 (`broad_quads`): tears are wider than those, a finer voxel doubles the time, and on an armor of 18,500 quads it made the rows ragged, with 2.4% of irregular vertices instead of 1.6%. Growing always comes first: shrinking first opens holes in thin metal. A sheet, with long open borders, has no inside to fill and is left as it is.
- **Mend what came out in shreds** (`services/surface_seal.py`). The AI makes thin cloth as two walls full of holes. A mesh with more than 100 tunnels is taken for torn: a dress has 902 and a bust 753, and no whole piece measured has more than 62. Its gaps are filled at three widths, up to ten quads across, and a filling is kept only where it is a thin plug through the wall, so sleeves, necklines and visors stay open.
- **Fill the grooves no quad fits in**, beside a lace or an engraving. A gap with no bottom goes through, like the one between two legs, and stays.
- **Lay the quads out on the plain shape** (`services/surface_relief.py`), as an artist does: laces, wires, stitches and engraving narrower than 1.2 of the engine's quads go, steps and corners stay. It is the rolling guidance filter of [Zhang et al.](https://doi.org/10.1007/978-3-319-10578-9_53) on the way the triangles face, and the points that fit it best. The heat map reads the shape with its relief. Relief like that used to twist the whole flow and take the quads of the plain walls.
- **Judge the quads by the shape that is shown** (`Shape` in `services/surface_quadrics.py`). The plain shape has no rims, belts or plates left, so quads taken out by it alone lose them. As soon as the quads come from the engine they are laid back on the shape with its relief, and from there on a change costs what it takes from the real surface. Only relief narrower than 0.8 of a final quad is left out: with it the wrinkles of a hat made the rows ragged.
- **Find the creases on the shown shape too**, almost without blur, so the two edges of a rim stay two lines. They are carried to the plain shape, where the rows are laid out.
- **Both sides alike without a mirror** (`Twin` in `services/surface_field.py`). When 70% of a surface is alike across an axis, each side pulls the directions of the other. It is soft, so what is on one side only keeps its own rows. The engine places the quads on its own afterwards, so the two sides come out similar and not equal.
- **Draw the flow only for what stays**. The flow is designed on a copy softened until no bump closer to the next than three of the final quads is left (`services/surface_soften.py`), as an artist ignores what the mesh will not show. The heat map has no say in it: letting small quads keep more bumps slanted the rows of a helmet. Every bump that turned it before cost irregular vertices: a boot had 441 in its directions and now has at most 230. The quads are carried back to the real surface afterwards.
- **Sizes only choose what to take out**. The flow and the engine make quads that are all alike. Sizes inside the flow, as in ADR 0012, put irregular vertices and slanted rows where the sizes change.
- **Start dense**. The engine gets twice the quads asked for, never less than 24,000 and never more than 40,000 unless more were asked for (`dense_quads` in `core/quads.py`). With 12,000 a quad was wider than the frame of a visor or the rim of a plate. Moving the Quads slider and generating again starts from the same prepared surface.
- **Take quads out** (`services/surface_coarse.py`) until the number asked for is left, the cheapest first. What a change costs is the shape it loses, measured by the planes each vertex stands for (quadric error), plus a price for long edges. The corners of the shape weigh up to 13 times more than its walls, so the two edges of a thin sheet do not become one. Every way leaves only quads (`services/surface_rows.py`):
  - a whole row closes, also where it crosses itself;
  - one lap is cut out of a row that winds around a limb, which could not be closed whole;
  - three rows become one along a stretch, which is how the quads go from small to large;
  - one quad closes across its corners, or an edge turns, where that removes irregular vertices.
- The heat map still counts: its sizes are the weight of the shape at each vertex.
- Between rounds the vertices move between their neighbours along the surface and never into it, and a move that folds a quad is taken back.
- It stops early when the next quad would cost too much shape. A torn dress asked for 2,500 quads keeps about 7,300, instead of falling apart. It also stops within 5% of the number asked for.
- **Reweave** (`services/surface_reweave.py`), once the quads are few. The ones around some irregular vertices are replaced, inside the same outline, by the filling with the fewest: none in a rectangle, one in a triangle or a pentagon, two in what a single cut makes of those (`core/quad_fillings.py`). It is the cavity remeshing of [Reberol et al.](https://arxiv.org/abs/2103.04652) with patterns found by counting. A filling is refused when it leaves the surface by more than a quarter of a quad, cuts off a point, or slants the quads.
- **Auto** is how many quads there are by default (`services/surface_needs.py`). A curved surface needs quads as it bends, so the number is 150 times the bend, summed over the area and divided by the root of the area, between 1,000 and 6,000. Bumps under four of the same 12,000 quads do not count: they are for the normal map. A helmet comes to 2,300 and a lantern to 5,600. Where the user drew lines there are more, for the rows beside them (ADR 0013). The number is typed instead when Auto is off.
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

- **Pros:** no step of its own.
- **Cons:** at three times the reach a dress still had 38 of its 72 tunnels, locks of hair stuck together and so did the legs of a body.
- **Why not:** a gap that wide is a tear only where the filling is a thin plug.

### One number of quads for every mesh

- **Pros:** nothing to measure.
- **Cons:** 2,500 are enough for a helmet, and on a lantern or an engraved belt they leave no straight row between two details.
- **Why not:** it is what made the complex meshes look poor.

## Measured

The reference is a body made by an artist, the base mesh of MakeHuman. The others are generated meshes, three at a time on 4 cores. A sharp bend is one of more than 25 degrees between an edge and the next along a row.

| Piece | Quads | Irregular vertices | Mean corner off 90° | Sharp bends | Gap to the original, before → now |
|---|---|---|---|---|---|
| Body made by an artist | 13,378 | 2.4% | 12° | 6.0% | |
| Head | 1,702 | 1.9% | 5.8° | 0.4% | 0.88 → 0.88 |
| Helmet | 2,074 | 1.2% | 6.0° | 2.7% | 0.50 → 0.43 |
| Bust | 2,562 | 2.5% | 8.5° | 2.9% | 1.32 → 1.39 |
| Boot | 2,834 | 3.4% | 8.7° | 4.4% | 0.77 → 0.77 |
| Hat | 2,911 | 4.4% | 14.6° | 5.0% | 0.43 → 0.38 |
| Car | 3,042 | 3.2% | 6.9° | 1.8% | 0.42 → 0.38 |
| Sword | 3,803 | 1.7% | 4.6° | 0.9% | 0.11 → 0.09 |
| Body | 3,836 | 2.4% | 7.3° | 0.9% | 0.24 → 0.24 |
| Belt | 4,538 | 2.7% | 8.5° | 1.9% | 0.96 → 0.96 |
| Lantern, no mirror | 4,970 | 4.0% | 11.1° | 3.4% | 0.57 → 0.54 |
| Staff | 5,794 | 3.3% | 9.2° | 1.6% | 0.14 → 0.12 |
| Dress, no mirror | 5,955 | 9.0% | 14.7° | 12.5% | 0.92 → 0.89 |

The gap is what 95% of the original stays within, as a percentage of the size of the piece. Before is without the shown shape, the creases on it and the 24,000 dense quads, which came out with 0 to 13% fewer quads and, on average, 0.2 points fewer irregular vertices: the shape is closer and the rows are not calmer everywhere.

The car is a simple shape made for the test. The engine is chaotic: a small change moves a piece by half a point either way. At the same number of quads the reweave takes out about one irregular vertex in six: 5.2% to 4.4% on the boot, 6.9% to 5.4% on the belt. It takes 7 seconds on the boot and 14 on the belt.

## Consequences

- **Positive:** the rows of every whole piece bend less than those of the artist, and both edges of each metal sheet stay.
- **Positive:** a plain mesh gets few quads and a complex one the ones it needs, with nothing to set.
- **Negative:** a thin wire bends everywhere, so a necklace gets the most there are, 6,000.
- **Negative:** relief finer than about a quad does not guide the rows. The eyes and the mouth of a face with few quads are only hinted at unless lines are drawn around them (ADR 0013).
- **Negative:** a torn dress still comes out uneven, with holes in the skirt, about 110 folded quads and a few open edges. Hair in thin locks and feathers are also uneven.
- **Negative:** a net or chain mail has as many tunnels as a torn cloth, and is mended into a plain wall.
- **Negative:** an open sheet with one very dense corner keeps its relief, because comparing its triangles would not fit in memory.
- **Negative:** without a mirror the two sides come out similar, not equal.
- **Negative:** starting from 24,000 quads takes 20% to 70% longer than from 12,000.
- **Negative:** cleaning takes longer, by half a minute more for a torn mesh.

## How to undo

Remove `surface_seal.py` and `surface_relief.py` with their calls in `surface_clean.py` and `geometry_worker.py`, and `detailed` in `Prepared`, for the relief to guide the quads again. For all of it, remove the `clean` step and the `coarsened` call from `geometry_worker.py`, turn `auto_quads` off by default, pass the quads asked for in place of `dense_quads`, and set the default back to 12,000.
