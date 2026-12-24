# ADR 0013: Lines drawn over the mesh guide the edges

- **Status:** Accepted
- **Date:** 2026-12-23

## Context

The flow follows the creases and corners it finds (ADR 0010). A smooth body has few of them, so the rows of quads around a shoulder, a chest or an eye go wherever the surface leaves them. Whoever is going to animate the mesh knows where the loops have to be, and it is cheaper to say so before the quads are made than to repair them after.

## Decision

- **Flow** is a tab beside the heat map with one tool: drag over the model and a line stays there. It goes across, along or around anything, and one that comes back to its start closes into a ring. Shift erases the line under the mouse, the bin erases them all, Esc puts the pen down and the eye hides the lines. There is no other tool and no line is suggested.
- When the quads are made, a drawn line is a guide (`services/surface_drawn.py`, called by `design_flow`), and one drawn along a crease moves onto the crease. What runs along the cut of a mirror is left out, because the cut is an edge already. It says which way the quads around it run, and no row of edges has to lie on it. The engine still needs something to hold, or its patches grow long and the quads in them slant: from the middle of each line a row follows the flow for as long as the line, and that row is held, unless another one is closer than 2.5 quads (`surface_streams.py`). A crease of the mesh gives way to it (`beside_guides`), and the row weighs as much as a wall when quads are taken out (ADR 0016), so that it is still there at the end. An edge exactly on every drawn line was tried first: it copied every waver of the hand, and the irregular vertices went where the lines met.
- A ring that lies on a wall, like one around an elbow, a kneecap, an eye or a mouth, is not a guide: it asks for loops there. It does not enter the flow, because it may be less than two of the final quads wide, and all it did was to bend the rows beside it. Once the quads are few, the ones inside it are inset, as an artist does (`services/surface_loops.py`): one ring of edges on the line, another inside it, and the rest in the middle. The irregular vertices stay around the ring, and the rows of the limb go on unchanged. A ring that goes around a limb still guides the flow. The two are told apart by the way the wall faces: along the line, or away from its middle. The wall also has to go on inside the ring, which it does not under a neck or over a hole.
- A ring that crosses a mirror is made the same on both sides, once the sides are joined. One with no room for loops, against an open border or as wide as the limb, changes nothing.
- The pen follows the mouse on a short string and the finished line is smoothed and laid back on the surface, so a shaky hand still gives an even line. A line may start just beside the mesh, to go across an arm. An end near the end of another line continues it, so a ring can be drawn in pieces while the view turns.
- A line that starts or ends within 24 pixels of another one, of a reflection or of a mirror meets it exactly there, and what went a little past is cut off. A dot shows the place before the press and before the release. A line that goes on farther crosses the other as drawn.
- The mirror reflects every line, on the screen and in the quads (ADR 0011).
- The lines are a property of the original, in its own space: undo, copies and the `.blend` keep them, and they show over the result as well, where they can be changed before generating again. With them are saved eight vertices, chosen to span the mesh, and where they were. When a new origin or an applied transform moves all of them by one transform, the lines move by it too; when the mesh is sculpted they stay where they are.
- The lines on the screen stay on the graphics card from one frame to the next, because sending hundreds of them again slowed the view down: `_guides` in `ui/flow_view.py` is a cache of the drawing, cleared in `unregister`, and holds no datablock.
- Nothing holds an evaluated mesh between two moves of the mouse. Erasing or keeping a line changes the original, which frees it, so all the lines of a stroke that crossed a gap are laid on the surface before the first one is kept.

## Alternatives considered

### A second tool that turns a stroke across a limb into a ring

- **Pros:** one gesture for a joint.
- **Cons:** another button, and a guess about what is behind the stroke.
- **Why not:** a line drawn freely already does it. The loops of a limb close around it anyway (ADR 0010), so a stroke over the visible side sets where one of them lies.

### Hold a small ring in the flow, with smaller quads around it

- **Pros:** one way for every line.
- **Cons:** the engine places irregular vertices where it wants, and the rows around the ring go when quads are taken out.
- **Why not:** the elbow of a body came out with a crooked pair of vertices and no ring. An inset is what [artists do](https://blenderartists.org/t/how-do-i-fix-this-knee-topology/1653202) for a knee: it adds quads there and nowhere else.

### Grease Pencil or curves over the mesh

- **Pros:** drawing tools that exist already.
- **Cons:** another object in the scene and another mode, where the mirror and the panel know nothing of the lines.
- **Why not:** more to learn and to clean up.

### Draw over the finished quads to correct them

- **Pros:** the mistake is in sight.
- **Cons:** a local repair adds irregular vertices around it.
- **Why not:** the whole flow can agree with a line that is known from the start. The lines stay over the result, so drawing one and generating again gives the same comfort.

## Consequences

A body of 330,000 triangles with five lines, 8,000 quads asked for and a mirror on X, on 4 cores:

| | Without lines | With lines |
|---|---|---|
| Quads | 8,080 | 7,888 |
| Irregular vertices | 0.7% | 0.8% |
| Time | 25 s | 23 s |

The same body with a mirror on X and the number of quads on Auto, before and after a drawn ring became loops:

| | Before | After |
|---|---|---|
| Circles on an elbow, a knee, an eye and a mouth | none made | all four |
| Mean angle between the final quads and a ring drawn around the arm | 13° | 7° |
| Irregular vertices with all of them | 2.7% | 3.8% |

Of 285 circles placed at random over eight meshes, three in four became loops. The others were mostly as wide as the limb they were on.

- **Positive:** the loops go where the animation needs them, at no cost in time.
- **Negative:** a line says which way the rows run, not where each one lies. A mesh that is sculpted and only then gets a transform applied leaves its lines behind. A circle adds eight or so irregular vertices around it, as every inset does. Lines that ask for shapes a grid cannot take, such as a small star, add irregular vertices.

## How to undo

Remove `core/pen.py`, `flow_pen.py`, `services/flow_lines.py`, `services/surface_drawn.py`, `services/surface_loops.py` with the two calls of `with_loops` in `geometry_worker.py`, `ui/flow_view.py` and the operators `draw_flow_line`, `aim_flow_pen` and `erase_flow_lines` with their shortcuts, the properties `lines`, `anchors`, `anchors_at`, `show_lines` and `flow_pen`, the `FLOW` tab, `Drawing` in `runtime/retopology.py`, the `drawn` parameter of `design_flow` and the `rows` parameter of `coarsened`.
