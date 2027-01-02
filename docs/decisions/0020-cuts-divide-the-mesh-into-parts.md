# ADR 0020: Cuts divide the mesh into parts

- **Status:** Accepted
- **Date:** 2027-01-01

## Context

A generated character is one skin: the boots, the belt and the hands are not pieces of their own. Who rigs it, gives each piece a material or keeps the boots for another character has to cut it first. Cut before the retopology, the pieces come out of it with other vertices on each side of the cut, and a gap shows between them. Cut afterwards, the cut goes through the quads at an angle and leaves triangles.

The lines of ADR 0013 do not help. The rows follow their way, and no row has to lie on one (ADR 0019).

## Decision

**Cut** stands under **Draw** in the **Flow** tab, in a row of its own, and works the same way: a button with the mirror, a bin, Shift and Esc. Each row is on its own: its mirror button, its bin and Shift reach only what its tool made, so clearing the lines keeps the cuts. There is no other setting.

What a stroke does:

- **From side to side** it goes right through the mesh, as a knife would from where the user looks. Only what the stroke passes over is cut: not an arm behind the chest. It goes on past its ends until the mesh ends, so a stroke that stops a little short still cuts (`core/knife.py`, `services/knife.py`).
- **Through a hollow thing**, such as a boot, a sleeve or a cup, it cuts every wall at once (`services/knife_walls.py`): what runs around inside the ring of a cut is cut with it. Where the surface can then still be walked around the cut, the shortest walls that end that are cut too (`core/min_cut.py`, a minimum cut: Ford and Fulkerson 1956). One that the stroke does not pass over is only taken when it is small. Something small and loose inside, like an eye in a head, stays whole, and so does a speck beside a much longer cut, like the end of a lace. The walls behind are saved with the cut in front of them, and are erased with it.
- **Back to its start** it cuts out what is inside it, on the side that is seen. What was cut out stays whole: a cut that comes up to it from outside stops there.
- Both are the same step. The stroke is the outline of an area on the screen, and the border of that area on the surface is the cut. What an outline encloses lies on the left of it. Outlines may lie over each other: where two do, each place goes with the last one.

The cuts are kept with the lines of the original, marked as cuts. The original is never changed. Each part gets a soft colour over the model, and a part and its reflection have the same one (`parts_on_screen.py`, `ui/parts_view.py`).

With a mirror on, both sides of the mesh are made alike, so the knife cuts that mesh and not the one on the screen: the two sides of a generated mesh are never exact reflections, and the image of a cut would miss walls that only one of them has. A cut that goes over the mirror is the one on the side where the stroke began, an outline on the side that holds more of it, and its reflection is the other side. A cut on one side only, drawn with the mirror button off, is made on both sides, and the side nobody asked for is put together again at the end. With more than one mirror on, the mesh is made alike across all of them, and the rows are laid with the first one, as in ADR 0019.

How the quads are made (`reflow/cuts/`):

A mesh that comes in shreds, such as generated cloth, is mended before it is divided, because a part has a border and what has one is never mended (`services/surface_clean.py`). In the torn mesh one stroke is hundreds of short cuts, one through every shred. They are carried over to the mended surface together, as one cut where the same two sides of the mesh meet (`services/cut_carried.py`).

1. **Divide** (`services/surface_cut.py`, `services/sections.py`). The triangles are divided exactly along the cuts, each wall with the ones behind it (`services/cut_sides.py`). A ribbon stands on the surface along each of them, and the cut is where the ribbon goes through (`services/surface_ribbon.py`), so a line that lies a little above or below a rough surface still divides it. Each section knows whether the mirror goes through it, and is made once if it is the image of another. A section of less than six quads is no part: its shortest cut is left out, and no other one of the same stroke. Where a cut goes through something less than two quads around, such as the lace of a boot, there is no room for a row of them, and both sides are closed there. Any other opening that small in a section is a hole of the mesh and is closed as well. A loose piece goes with the section it is closest to.
2. **Share the quads.** The heat map is made for the whole mesh, and each section gets quads by what it needs there, so that they are as large on both sides of a cut.
3. **Lay.** The cut went through the triangles wherever they were, and leaves edges next to nothing on the rim. The engine piles quads up along those, so they are taken out first (`rims.py`). It also closes every opening too small for a ring of quads, as a hole of the mesh. That is done before the cut here, because afterwards the end of a finger looks the same, and of a part only the openings it did not have when it was cut are closed (`services/surface_prep.py`). Each section goes through the whole path of ADR 0019 by itself, in a process of its own. A section that was cut out on one side only is never made as if its sides were alike (`unlike.py`). Where a cut meets the mirror the engine may put the corner of its half a few vertices too far up, so that the end of the border lies folded on its reflection. It is opened before any other step looks at the mesh (`unfolded.py`), because they would pull all the rows around it into that one place. A part is small enough for the rows beside a strong corner to change its number of quads by a fifth, so the engine lays them once more when too few came (`runtime/corner_run.py`). Where the steps that straighten the rows worked the two sides of a part each in its own way, the kept side is taken twice (`halves.py`). On the tip of a finger it may leave dozens of tiny quads inside a ring of a few, which are laid again as few (`knots.py`).
4. **Small pieces** have no room for rows. A strip between two closed cuts, such as a belt, becomes level rings (`bands.py`). Something long and thin, less than nine quads around, such as a bar or a strap, becomes rings straight across it from one cut to the other or to its tip (`rods.py`): the steps of the whole path take every narrow edge of it for a shape of its own and give it a hundred times the quads it should have. Any other small piece, such as a buckle, becomes a grid (`patches.py`). Its corners are where its border turns. Where it turns less than four times the other corners of the grid are folded in, so that no quad has three vertices on a straight border. The grid is laid through a flat map of the piece (`chart.py`, Tutte 1963), which never folds. A piece that no grid fits, such as a glove, goes through the whole path after all, with the quads it needs for that.
5. **Agree on the number.** The vertices along a cut are counted on both sides. A column of quads that opens or closes near the border brings them to the same even number (`borders.py`, `columns.py`). The places they agree on are as crowded as both sides are there, and where the vertices of one side would still run apart from the other along the cut, a column more or less keeps them together (`drift.py`). A cut that ends at the border of the mesh can have an odd number on one side only. A row of quads from the cut to that border gives it one more, and does the same for a strip too narrow for a column to open in (`more.py`). Where the two sides of a part are not each other's image across the mirror, as with the loose pieces of a car, each side is made to fit on its own (`beside.py`). Cuts with a strip between them have to agree all together, also where the strip ends at a small piece. Every place where cuts meet gets a vertex (`corners.py`), quads with three vertices on a straight cut are folded into the rows, and two quads around one vertex become one (`flat_corners.py`).
6. **Meet.** The cut is a rail. The vertices of both sides slide along it to the same places, as evenly as they can be, with one on each sharp corner (`rail.py`). A cut around thin cloth has its two faces closer together than the vertices on it, so each border is followed along the cut in its own order, and not taken to the nearest place. The way they go is shared with the rows close to the cut, which then find back to good shapes: nearly square, but rows that lie close together stay closer than others, because there is no room for squares between a cut and a crease (`relaxed.py`).
7. **Along the mirror** there is a row of vertices already, so a mesh that is cut there is made in one piece and parted afterwards (`halves.py`).

Each part becomes an object of its own in the `Low Poly` collection, `<name> Part 1` and so on, the largest first. Both sides of a cut have their vertices in exactly the same places, so joining two parts and merging by distance closes the cut. `wf_create_retopology.parts` of the original names them. They are selected together after they are made, and any of them stands for the original in the panel. The Texture card paints all the parts on one set of maps (ADR 0015).

Where nothing is cut, nothing in `reflow/cuts/` runs, and the quads are the same as before. One fix is shared: an opening of the surface is no longer taken for a gap in the quads when its corners came out rounded, which put a lid on it (`services/surface_gaps.py`). Parts always have openings, and other open meshes gain from it too.

If the parts cannot be made, the user is told so. The older way, which knows nothing of cuts, is not asked: it would give the mesh back whole.

## What was measured

On a body of a million triangles with 4,000 quads asked for, and 5,000 in the last row:

| Cuts | Quads | Vertices on the cuts without a partner | Folded quads |
|---|---|---|---|
| A pane on the belly | 3,976 | 0 | 0 |
| A pane on each leg | 4,082 | 0 | 0 |
| A belt with a buckle | 3,989 | 0 | 0 |
| Waist and a slant across it, without a mirror | 3,954 | 0 | 0 |
| Waist, and one wrist alone | 3,705 | 0 | 0 |
| Down the middle and the waist | 3,740 | 0 | 0 |
| Boots, belt, neck and wrists, with lines drawn and paint on the head | 4,948 | 0 | 0 |

They took 35 to 103 seconds on four cores. The same body without a cut took 51 to 62. The corners of the quads are as square with a cut as without one: 6 to 8.5 degrees from it on the mean, and 6.7 without.

A head in three parts, a cup, a hat brim and a figure of 300 quads in five parts came out the same way, without a gap or a fold. A lantern of 6,000 quads, cut across the six thin bars that hold its hat, has no gap either, but 39 folded vertices in those bars.

Ten other generated models, from 80,000 to a million triangles, were made whole and then cut, with as many quads asked for:

| Model | Parts | Quads whole | Quads cut | Vertices on the cuts without a partner | Folded whole | Folded cut |
|---|---|---|---|---|---|---|
| Sword | 3 | 3,085 | 3,021 | 0 | 0 | 0 |
| Helmet | 2 | 5,176 | 5,060 | 0 | 0 | 0 |
| Bust | 2 | 5,020 | 4,920 | 0 | 0 | 0 |
| Hat | 2 | 4,060 | 4,070 | 0 | 0 | 8 |
| Boot | 3 | 4,897 | 5,439 | 0 | 0 | 4 |
| Necklace | 2 | 6,057 | 6,151 | 0 | 0 | 8 |
| Armour | 8 | 8,365 | 9,643 | 0 | 0 | 60 |
| Shorts | 2 | 4,984 | 4,999 | 0 | 0 | 4 |
| Car | 12 | 5,773 | 6,054 | 0 | 33 | 117 |
| Drill | 3 | 3,076 | 2,941 | 0 | 0 | 12 |

The cuts take longer than the whole mesh: 75 to 340 seconds on four cores, against 42 to 153. The armour gets a fifth more quads than asked for, because its thin plates need them once they are alone. The car is made of many loose pieces, some of them thinner than a quad, and about half of what is folded on it was so before its parts were fitted. On the armour it is a narrow strip at the belt.

## Alternatives considered

### Make the whole mesh and part it at the nearest row

- **Pros:** the fastest, and nothing has to fit afterwards.
- **Cons:** the cut is where the rows are, and not where the user drew it. Around a boot with a pointed top the rows are level.
- **Why not:** a cut that moves is not a cut. Along the mirror, where a row lies exactly on it, this is what is done.

### Hold a row on the cut inside the engine

- **Pros:** one mesh, so both sides agree by themselves.
- **Cons:** the engine lets go of held edges where they cost too much (ADR 0018), and lines that lie close, like both edges of a belt, pull its flow apart.
- **Why not:** where a single edge of the border is missing, the parts are still joined. Nothing in the engine promises the whole row.

### Divide the quads along the cut

- **Pros:** the cut is exact.
- **Cons:** triangles and slivers along it.
- **Why not:** the result is quads only.

### Separate parts by themselves

- **Pros:** nothing to draw.
- **Cons:** what a part is depends on what it is for.
- **Why not:** the user wants to say where.

### Do nothing

The user cuts the finished mesh by hand and repairs the border of every part.

## Consequences

- **Positive:** parts that fit without a gap, with rows that end level on the cut.
- **Positive:** no part knows the others, so they are made at the same time.
- **Negative:** it takes longer than the whole mesh, most of all with many parts on few cores.
- **Negative:** a part can have up to an eighth fewer quads than its share, where the rows the engine leaves room for never come.
- **Negative:** a bar thinner than a quad that is cut across can keep a few folded quads beside the cut.
- **Negative:** a part can come out with its rows slanted where the whole mesh has them straight, as on the barrel of the drill. The same part with a few quads more or fewer comes out straight, so another **Quads** helps.
- **Negative:** a part whose ends need different numbers of quads gets a pair of irregular vertices near a cut.
- **Negative:** a cut is kept as it lies on the mesh that the mirrors make. Where a mirror is turned on or off afterwards, it may no longer divide a mesh whose sides differ, and has to be drawn again.
- **Negative:** with **Auto** on, the number of quads is not known yet when the parts are tinted, and about 2,500 are taken for it. A part right at the limit of six quads can be tinted and then not made, or the other way round.
- **Negative:** a cut that runs along a face, and not across the piece, can leave a sheet next to nothing thick, which keeps a few folded quads.
- **Negative:** a small piece with a hole in it goes through the whole path, and its quads can be uneven.
- **Negative:** an outline drawn on a thin hollow wall cuts out the outer skin only. A stroke from side to side reaches both.
- **Negative:** where three faces share an edge, as where a sheet stands on a skin, a cut across that edge can leave a gap. Generated meshes seldom have such edges.
- **Negative:** with a mirror on, a hole that is only on the side that is not kept is not in the quads, with or without a cut.

## How to revert

Remove `reflow/cuts/`, `core/knife.py`, `core/min_cut.py`, `flow_knife.py`, `parts_on_screen.py`, `ui/parts_view.py`, `operators/pick_flow_tool.py` and the services `knife.py`, `knife_walls.py`, `surface_cut.py`, `surface_ribbon.py`, `cut_sides.py`, `cut_carried.py`, `sections.py`, `shown_parts.py` and `flow_cuts.py` from `addons/wf_create/`, and `knife_mirror` and the marks `cut`, `around`, `behind` and `parts` in `properties.py`, with what imports and calls them: `reflow/path.py`, `reflow/maker.py`, `operators/quads.py`, `operators/aim_flow_pen.py`, `operators/draw_flow_line.py`, `operators/erase_flow_lines.py`, `ui/retopology_panel.py`, `ui/flow_view.py` and the `__init__.py` of the add-on, of `operators/` and of `ui/`.
