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
- **Back to its start** it cuts out what is inside it, on the side that is seen. What was cut out stays whole: a cut that comes up to it from outside stops there.
- Both are the same step. The stroke is the outline of an area on the screen, and the border of that area on the surface is the cut.

The cuts are kept with the lines of the original, marked as cuts. The original is never changed. Each part gets a soft colour over the model, and a part and its reflection have the same one (`parts_on_screen.py`, `ui/parts_view.py`).

With a mirror on, both sides of the mesh are made alike, so a cut that goes over the mirror is kept on the side where the stroke began, and its reflection is the other side. A cut on one side only, drawn with the mirror button off, is made on both sides, and the side nobody asked for is put together again at the end. Of more than one mirror the first one counts, as in ADR 0019.

How the quads are made (`reflow/cuts/`):

1. **Divide** (`services/surface_cut.py`, `services/sections.py`). The triangles are divided exactly along the cuts. Each section knows whether the mirror goes through it, and is made once if it is the image of another. A section of less than six quads is no part: its shortest cut is left out. A loose piece goes with the section it is closest to.
2. **Share the quads.** The heat map is made for the whole mesh, and each section gets quads by what it needs there, so that they are as large on both sides of a cut.
3. **Lay.** Each section goes through the whole path of ADR 0019 by itself, in a process of its own. A section that was cut out on one side only is never made as if its sides were alike (`unlike.py`). Where a cut meets the mirror the engine may put the corner of its half a few vertices too far up, so that the end of the border lies folded on its reflection. It is opened before any other step looks at the mesh (`unfolded.py`), because they would pull all the rows around it into that one place.
4. **Small pieces** have no room for rows. A strip between two closed cuts, such as a belt, becomes level rings (`bands.py`). Any other small piece, such as a buckle, becomes a grid (`patches.py`). Its corners are where its border turns. Where it turns less than four times the other corners of the grid are folded in, so that no quad has three vertices on a straight border. The grid is laid through a flat map of the piece (`chart.py`, Tutte 1963), which never folds.
5. **Agree on the number.** The vertices along a cut are counted on both sides. A column of quads that opens or closes near the border brings them to the same even number (`borders.py`, `columns.py`). Every place where cuts meet gets a vertex (`corners.py`), quads with three vertices on a straight cut are folded into the rows, and two quads around one vertex become one (`flat_corners.py`).
6. **Meet.** The cut is a rail. The vertices of both sides slide along it to the same places, as evenly as they can be, with one on each sharp corner (`rail.py`). The way they go is shared with the rows close to the cut, which then find back to good shapes: nearly square, but rows that lie close together stay closer than others, because there is no room for squares between a cut and a crease (`relaxed.py`).
7. **Along the mirror** there is a row of vertices already, so a mesh that is cut there is made in one piece and parted afterwards (`halves.py`).

Each part becomes an object of its own in the `Low Poly` collection, `<name> Part 1` and so on, the largest first. Both sides of a cut have their vertices in exactly the same places, so joining two parts and merging by distance closes the cut. `wf_create_retopology.parts` of the original names them. They are selected together after they are made, and any of them stands for the original in the panel. The Texture card paints all the parts on one set of maps (ADR 0015).

Where nothing is cut, nothing in `reflow/cuts/` runs, and the quads are the same as before. One fix is shared: an opening of the surface is no longer taken for a gap in the quads when its corners came out rounded, which put a lid on it (`services/surface_gaps.py`). Parts always have openings, and other open meshes gain from it too.

If the parts cannot be made, the user is told so. The older way, which knows nothing of cuts, is not asked: it would give the mesh back whole.

## What was measured

On a body of 430,000 triangles with 4,000 quads asked for, and 5,000 in the last row:

| Cuts | Quads | Vertices on the cuts without a partner | Folded quads |
|---|---|---|---|
| A pane on the belly | 3,962 | 0 | 0 |
| A pane on each leg | 4,034 | 0 | 0 |
| A belt with a buckle | 4,146 | 0 | 0 |
| Waist and a slant across it, without a mirror | 4,090 | 0 | 0 |
| Waist, and one wrist alone | 3,913 | 0 | 0 |
| Down the middle and the waist | 4,006 | 0 | 0 |
| Boots, belt, neck and wrists, with lines drawn and paint on the head | 4,975 | 0 | 0 |

They took 30 to 99 seconds on four cores. The same body without a cut took 51 to 62.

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
- **Negative:** a part whose ends need different numbers of quads gets a pair of irregular vertices near a cut.
- **Negative:** with two or three mirrors on, a mesh with a cut drawn on it is made alike across the first one only, even where the cut turns out too small to divide it.
- **Negative:** with **Auto** on, the number of quads is not known yet when the parts are tinted, and about 2,500 are taken for it. A part right at the limit of six quads can be tinted and then not made, or the other way round.
- **Negative:** a small piece with a hole in it goes through the whole path, and its quads can be uneven.

## How to revert

Remove `reflow/cuts/`, `core/knife.py`, `flow_knife.py`, `parts_on_screen.py`, `ui/parts_view.py`, `operators/pick_flow_tool.py` and the services `knife.py`, `surface_cut.py`, `sections.py` and `flow_cuts.py` from `addons/wf_create/`, and `knife_mirror` and the marks `cut`, `around` and `parts` in `properties.py`, with what imports and calls them: `reflow/path.py`, `reflow/maker.py`, `operators/quads.py`, `operators/aim_flow_pen.py`, `operators/draw_flow_line.py`, `ui/retopology_panel.py` and the `__init__.py` of the add-on, of `operators/` and of `ui/`.
