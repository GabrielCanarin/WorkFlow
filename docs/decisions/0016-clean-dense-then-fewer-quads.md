# ADR 0016: Clean the mesh, start with many quads and take out the ones the shape does not need

- **Status:** Accepted, except that the engine lays out fewer quads than the dense number (ADR 0019)
- **Date:** 2026-12-24

## Context

The engine makes quads of about the same size and sees no detail smaller than one. Asked for 12,000, it covered plain walls with quads they did not need. Asked for the 2,500 a helmet deserves, it lost the second edge of the metal sheets and left teeth along the visor.

The meshes that come from the AI also have tears, crumbs and surfaces laid over each other. The engine follows them all.

## Decision

- **Clean** (`services/surface_clean.py`). The mesh goes through voxels: grown by half a quad and shrunk again, which closes the tears and joins what overlaps. Every place is then pulled back to the original wherever both face the same way, so scratches and corners stay. The voxel is a quarter of a quad. A gap that closes in front of a room leaves its skin inside, where nobody sees it, so skins that face inwards are taken out. Growing always comes first: shrinking first opens holes in thin metal. A sheet, with long open borders, has no inside to fill and is left as it is.
- **Mend what came out in shreds** (`services/surface_seal.py`). The AI makes thin cloth as two walls full of holes. A mesh with more than 100 tunnels is taken for torn: a dress has 902 and a bust 753, and no whole piece measured has more than 62. Its gaps are filled in rounds, from two to 28 quads across, and a filling counts only where it is a thin plug through the wall and the wall around it goes on the same way, so sleeves, necklines, visors and the gap between two legs stay open. The fillings only tell where cloth is missing (`services/surface_mend.py`): every place that has the original wall under it goes right back on it, and the rest becomes a smooth patch that ends level with what is around it. Loose threads are left out.
- **Fill the grooves no quad fits in**, beside a lace or an engraving. A gap with no bottom goes through, like the one between two legs, and stays. This is only for the plan: grooves up to 0.8 of a quad deep, such as the corner around a rivet, are back in the shape the finished quads are laid on.
- **Lay the quads out on the plain shape** (`services/surface_relief.py`), as an artist does: laces, wires, stitches and engraving narrower than about a quad go, steps and corners stay. Half a quad more also took the frame around the visor of a helmet, and bit into its edge. It is the rolling guidance filter of [Zhang et al.](https://doi.org/10.1007/978-3-319-10578-9_53) on the way the triangles face, and the points that fit it best. The finished quads are laid back on the shape with its relief, which the heat map also reads, and the rest is for the normal map. Relief like that used to twist the whole flow and take the quads of the plain walls.
- **Draw the flow only for what stays**. The flow is designed on a copy softened until no bump closer to the next than three of the final quads is left (`services/surface_soften.py`), as an artist ignores what the mesh will not show. The heat map has no say in it: letting small quads keep more bumps slanted the rows of a helmet. Every bump that turned it before cost irregular vertices: a boot had 441 in its directions and now has at most 230. The quads are carried back to the real surface afterwards.
- **Sizes only choose what to take out**. The flow and the engine make quads that are all alike. Sizes inside the flow, as in ADR 0012, put irregular vertices and slanted rows where the sizes change.
- **Start dense**. The engine gets twice the quads asked for, never less than 12,000 and never more than 40,000 unless more were asked for (`dense_quads` in `core/quads.py`). Moving the Quads slider and generating again starts from the same prepared surface.
- **Take quads out** (`services/surface_coarse.py`) until the number asked for is left, the cheapest first. What a change costs is the shape it loses, measured by the planes each vertex stands for (quadric error), plus a price for long edges. The corners of the shape weigh up to 13 times more than its walls, so the two edges of a thin sheet do not become one, and the row on a rim is held like one the user drew. Every way leaves only quads (`services/surface_rows.py`):
  - a whole row closes, also where it crosses itself;
  - one lap is cut out of a row that winds around a limb, which could not be closed whole;
  - three rows become one along a stretch, which is how the quads go from small to large;
  - one quad closes across its corners, or an edge turns, where that removes irregular vertices.
- The heat map still counts: its sizes are the weight of the shape at each vertex.
- Between rounds the vertices move between their neighbours along the surface and never into it, and a move that folds a quad is taken back.
- It stops early when the next quad would cost too much shape. A torn dress asked for 2,500 quads keeps about 7,300, instead of falling apart. It also stops within 5% of the number asked for.
- **Reweave** (`services/surface_reweave.py`), once the quads are few. The ones around some irregular vertices are replaced, inside the same outline, by the filling with the fewest: none in a rectangle, one in a triangle or a pentagon, two in what a single cut makes of those (`core/quad_fillings.py`). It is the cavity remeshing of [Reberol et al.](https://arxiv.org/abs/2103.04652) with patterns found by counting. A filling is refused when it leaves the surface by more than a quarter of a quad, cuts off a point, or slants the quads.
- **Auto** is how many quads there are by default (`services/surface_needs.py`). A curved surface needs quads as it bends, so the number is 150 times the bend, summed over the area and divided by the root of the area, between 1,000 and 6,000. Bumps under four of the dense quads do not count: they are for the normal map. A helmet comes to 2,300 and a lantern to 5,600. Where the user drew lines there are more, for the rows beside them (ADR 0013). The number is typed instead when Auto is off.
- The heat map is read from the clean mesh, beside the engine. The background Blender uses one thread for its vectors, which made the flow twice as fast: they are too short to share. The millions of pairs of triangles the relief is read from are long enough, and numpy works on them in four threads. Every such change has to give the same mesh bit by bit: the engine turns a difference in the last digit into other quads.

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

| Piece | Quads | Irregular vertices | Mean corner off 90° | Sharp bends | Without mending, grooves and relief |
|---|---|---|---|---|---|
| Body made by an artist | 13,378 | 2.4% | 12° | 6.0% | |
| Helmet | 1,998 | 1.4% | 6.2° | 2.6% | 2,354, 1.2% |
| Bust | 2,266 | 2.6% | 8.8° | 3.0% | 5,050, 11.5% |
| Boot | 2,586 | 3.2% | 7.2° | 3.9% | 3,785, 4.4% |
| Hat | 2,595 | 3.7% | 11.8° | 4.7% | 3,233, 3.8% |
| Car | 2,882 | 3.2% | 7.0° | 1.1% | 3,188, 3.1% |
| Sword | 3,540 | 1.6% | 5.1° | 0.7% | 3,815, 1.6% |
| Body | 3,774 | 2.1% | 5.1° | 0.8% | 3,732, 2.7% |
| Belt | 4,197 | 2.3% | 5.8° | 0.8% | 5,787, 5.4% |
| Lantern | 4,606 | 3.6% | 11.0° | 2.7% | 5,266, 3.9% |
| Staff | 5,287 | 3.0% | 9.0° | 1.3% | 5,902, 3.2% |
| Dress | 5,972 | 7.5% | 14.9° | 8.8% | 7,954, 15.0% |

The car is a simple shape made for the test. The engine is chaotic: a small change moves a piece by half a point either way. At the same number of quads the reweave takes out about one irregular vertex in six: 5.2% to 4.4% on the boot, 6.9% to 5.4% on the belt. It takes 7 seconds on the boot and 14 on the belt.

## Consequences

- **Positive:** the rows of every whole piece bend less than those of the artist, and both edges of each metal sheet stay.
- **Positive:** a plain mesh gets few quads and a complex one the ones it needs, with nothing to set.
- **Negative:** a thin wire bends everywhere, so a necklace gets the most there are, 6,000.
- **Negative:** relief finer than about a quad does not guide the rows. The eyes and the mouth of a face with few quads are only hinted at unless lines are drawn around them (ADR 0013).
- **Negative:** a torn dress still comes out uneven, with holes in the skirt, about 100 folded quads and a few open edges. Hair in thin locks and feathers are also uneven.
- **Negative:** a net or chain mail has as many tunnels as a torn cloth, and is mended into a plain wall.
- **Negative:** an open sheet with one very dense corner keeps its relief, because comparing its triangles would not fit in memory.
- **Negative:** cleaning takes longer, by half a minute more for a torn mesh.

## How to undo

Remove `surface_seal.py` and `surface_relief.py` with their calls in `surface_clean.py` and `retopology_steps.py`, and `detailed` in `Prepared`, for the relief to guide the quads again. For all of it, remove the `clean` step and the `coarsened` call from `retopology_steps.py`, turn `auto_quads` off by default, pass the quads asked for in place of `dense_quads`, and set the default back to 12,000.
