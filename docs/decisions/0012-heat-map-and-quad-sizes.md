# ADR 0012: A heat map decides the size of the quads

- **Status:** Accepted, except that the sizes no longer enter the flow or the engine: they choose which quads are taken out (ADR 0016)
- **Date:** 2026-12-22

## Context

Quads of one size waste faces on flat parts and lose the shape where it bends. The engine accepts a size per triangle, but it averages them over each patch of its layout. A shield has 16 patches, so asking for quads 3 times larger on one half gave no difference at all. The user has to see where the quads will be small before waiting for a retopology, and most of the fine detail of a sculpt belongs in a normal map, not in the mesh.

## Decision

- **Heat Map** paints the selected mesh as soon as its tab is open, and not before: Settings is the tab that opens first, so a click on a mesh neither reads nor colours it. In the map, red asks for small quads, blue for large ones. It needs nothing painted by hand. **Detail** sets how far apart the sizes are (at 75%, the default, the largest side is about 1.8 times the smallest, at 100% it is 2.25 times) and **Relief** sets how high a detail must stand to deserve quads. Both are properties of the mesh. The eye hides the map, like the one of the mirror (ADR 0011).
- `services/surface_heat.py` reads the map from a copy of up to 120,000 triangles. Heat is how much the surface bends compared with the rest of the same mesh. The height of a detail is the difference between the highest and the lowest place around it, measured from a softened surface, not the height at the vertex, which is zero along the very line of a corner. A strong corner keeps its full heat until the relief passes it. Parts that nobody sees from outside, such as the inside of a skirt, are cold: rays from 6,000 places look for a way out.
- The map is read once, in the background Blender (ADR 0010), at five reliefs. `ui/heat_view.py` keeps the five levels on the graphics card and the shader blends them, so a slider sends a few numbers and the colours follow in the same frame. `heat_reader.py` is a timer like `sides_check.py`: drawing only asks for a map. It keeps the last four maps, numbers and no datablock, and `unregister` clears them. A mesh that was edited or sculpted is read again.
- Reading the map is a second background job, `state.heat_job`, next to the single job of ADR 0007. It uses the processor for some seconds and never the AI engine, so it does not have to wait for a generation.
- The sizes enter the design of the flow, not only the engine (`surface_field.py`). Rows of quads can only become smaller where a row ends, and that needs an irregular vertex. The directions are solved as if the surface were stretched by the sizes asked for, which turns them near a change of size, so those vertices appear where the sizes change and nowhere else. The patches of the engine then follow the colours. Neighbouring quads never differ by more than about 20% in the sizes asked for. The engine evens the sizes out, so it is asked for more than it delivers: the map asks for up to 4.6 times and `surface_flow.py` pushes that a third further as a power. Asking for more than that made the real difference smaller again, so 100% of Detail stops there, and the two example quads at the bottom of the view show what comes out and not what is asked for.
- The engine looks for the number of quads by trying, and gives up when the number comes down slowly. With sizes it always starts from too few quads and climbs, which took a dress from 14,166 to 11,774 quads when 12,000 were asked for.
- Two brushes correct the map by hand. **Paint** asks for more quads and with Shift for fewer; **Blend** makes a place like what is around it. A brush stays in hand until its button is pressed again or Esc is, so the view can turn between strokes, and its size changes with F as in the rest of Blender. Before the press the area it reaches is filled on the mesh with the colour to come, the reflections too, and a badge beside the mouse says more (+), fewer (-) or like around (=). The shortcuts only poll with a brush in hand and the map on screen (`on_screen.py`).
- Paint is two numbers per vertex, how much of the map is covered and the heat laid on it (`services/heat_paint.py`). Every touch brings the heat closer to a goal, so touches add up without leaving the scale and what is not covered keeps following the sliders. It is an attribute of the mesh, `wf_create_heat`: undo, copies and the `.blend` keep it, and it also lies on the quads, where it can be changed before generating again.
- The button with the mirror beside the brushes decides, stroke by stroke, whether the paint is reflected across the axes of the mirror (ADR 0011). Two sides that are alike seldom are to the last detail, and a buckle on one of them needs its own quads. The reflection is painted with the stroke, so turning the button or the mirror off later takes nothing away.
- A stroke shows from memory and is written once, when the button is released, because writing an attribute sends the whole mesh to the graphics card again. `paint_mark` changes with every stroke, so the view knows when undo brought other paint back. The brush waits while the quads are being made, because they are made from the paint that was there when the button was pressed. Paint over geometry that only a modifier makes, such as the copies of an Array, has no vertex to stay on and is lost.

## Alternatives considered

### Only give the sizes to the engine

- **Pros:** no change in the flow.
- **Cons:** 1.0 to 1.2 times of difference on pieces with few patches.
- **Why not:** the map would promise what the mesh does not do.

### Slide the quads after they are placed

- **Pros:** works on any layout.
- **Cons:** 1.0 to 1.6 times, and stretched quads.
- **Why not:** it cannot add or end a row.

### Cut the patches along the borders of the colours

- **Pros:** simple to explain.
- **Cons:** rows still cross the cut with the same number of quads: 1.2 to 1.5 times.
- **Why not:** weaker than solving the directions with the sizes.

### A paint tool of Blender, on vertex colours or weights

- **Pros:** brushes that exist already.
- **Cons:** the map turns into colours that hide the automatic one and stop following the sliders. It needs another mode, where the mirror, the panel and the engine know nothing of each other.
- **Why not:** two brushes over the live map are less to learn.

## Consequences

Four real pieces, 12,000 quads asked for, Detail at 75%, on 4 cores. The difference is between the fifth of the mesh with the largest sizes asked for and the fifth with the smallest.

| Piece | Difference before | Difference now | Quads | Irregular vertices before | Now | Time before | Now |
|---|---|---|---|---|---|---|---|
| Shield | none | 1.9 times | 11,968 | 0.1% | 1.5% | 52 s | 28 s |
| Sword | none | 1.3 times | 12,174 | 0.5% | 0.5% | 42 s | 24 s |
| Dress, visible part | 2.1 times | 2.2 times | 12,126 | 5.7% | 6.8% | 58 s | 33 s |
| Lantern | 1.3 times | 2.0 times | 11,782 | 2.2% | 2.3% | 116 s | 72 s |

When this was measured, a generation started from the copy already thinned for the map; now it starts by cleaning the mesh (ADR 0016). A second one of the same mesh starts from the surface already rebuilt. That, the changes to the engine (ADR 0009) and the squaring of the quads (ADR 0010) are part of the times above; the differences between sizes of the dress were measured before them.

- **Positive:** the parts that bend get the quads that the flat and hidden parts do not need. The hidden parts of the dress take 28% fewer.
- **Negative:** the difference is larger where the layout is simple. A thin blade is hot almost everywhere and changes little. At 100% a very torn mesh may end about 10% away from the number asked for. Reading the map of a million triangles takes about 20 seconds the first time, in the background.

## How to undo

Remove `core/heat.py`, `services/surface_heat.py`, `services/heat_paint.py`, `services/heat_stroke.py`, `dab_under` in `services/brush_aim.py`, `heat_brush.py`, `runtime/heat.py`, `heat_reader.py`, `ui/heat_view.py`, `ui/brush_cursor.py` and the operators `paint_heat`, `aim_heat_brush`, `size_heat_brush`, `pick_heat_brush` and `erase_heat_paint` with their shortcuts, `state.heat_job`, the brush settings and the properties `detail`, `relief`, `paint_mark`, `brush_mirror`, `retopology_tab` and `show_heat` with their panel rows, the `sizes` parameters in `surface_flow.py` and `surface_coarse.py`, and `reflow/sizes.py` with the strokes in `reflow/by_hand.py` (ADR 0019).
