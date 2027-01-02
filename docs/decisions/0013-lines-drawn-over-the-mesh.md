# ADR 0013: Lines drawn over the mesh guide the edges

- **Status:** Accepted
- **Date:** 2026-12-23

## Context

The flow follows the creases and corners it finds (ADR 0010). A smooth body has few of them, so the rows of quads around a shoulder, a chest or an eye go wherever the surface leaves them. Whoever is going to animate the mesh knows where the loops have to be, and it is cheaper to say so before the quads are made than to repair them after.

## Decision

- **Flow** is a tab beside the heat map with one tool: drag over the model and a line stays there. It goes across, along or around anything, and one that comes back to its start closes into a ring. Shift erases the line under the mouse, the bin erases them all, Esc puts the pen down and the eye hides the lines. No line is suggested. A second tool, **Cut**, came later: it divides the mesh and guides nothing (ADR 0020).
- What follows about the quads is how the older way makes them. The layer that makes most meshes now lets a line lead the rows without holding one on it, and turns small circles into rings by other rules (ADR 0019).
- When the quads are made, a drawn line is a row of edges (`services/surface_drawn.py`, called by `design_flow`), not exactly on the drawing but on its place with the shake of the hand evened out. The flow is made around it: the rows beside it run along, and the irregular vertices go where the shape leaves room for them, between one ring and the next. One drawn along a crease moves onto the crease, a crease beside a line gives way to it (`beside_guides`), and what runs along the cut of a mirror is left out, because the cut is an edge already. The quads that stay are smaller beside a line, and with the number of quads on Auto there are more of them (`quads_beside`), because rings that are taken out again are of no use. The row weighs as much as a wall when quads are taken out (ADR 0016).
- A small ring on a wall, like one around an elbow or a kneecap, is made at the end. Less than five of the first, small quads from its middle to its edge, it has no room for the flow to go around inside it, and held there it only bent the rows beside it. Once the quads are few, the ones inside it are inset, as an artist does (`services/surface_loops.py`): one ring of edges on the line, another inside it, and the rest in the middle. The rows of the limb go on unchanged. A ring that goes around a limb, a neck or a hole is not one of these: the wall has to face away from its middle and go on inside it. Nor is a small ring that runs beside other lines for a third of its way, like a mouth inside the line around the chin: their rows have to agree, so all of them are in the flow.
- With a mirror on, a line with both ends on the mirror is a ring together with its reflection.
- A ring that crosses a mirror is made the same on both sides, once the sides are joined. One with no room for loops, against an open border or as wide as the limb, changes nothing.
- The pen follows the mouse on a short string and the finished line is smoothed and laid back on the surface, so a shaky hand still gives an even line. A line may start just beside the mesh, to go across an arm. An end near the end of another line continues it, so a ring can be drawn in pieces while the view turns.
- A line that starts or ends within 24 pixels of another one, of a reflection or of a mirror meets it exactly there, and what went a little past is cut off. A dot shows the place before the press and before the release. A line that goes on farther crosses the other as drawn.
- The button with the mirror beside the pen decides, line by line, whether it is reflected across the axes of the mirror (ADR 0011). Each line keeps the mirrors it was drawn with, so turning the button or the mirror off later takes no reflection away, and turning the mirror on adds none to a line made for one side. They are saved with the place where they divided the mesh and move with an applied transform like the line itself: after a quarter turn a mirror across X is one across Y. While a mirror is on, its reflections are where it divides the mesh now. A line for one side does not end on the mirror, nor continue one that is reflected. Lines saved before this follow the mirror of the mesh.
- Shift erases by the same button: a line with its reflections, or only the side under the mouse. What is left goes on as a line of its own, in the place where it was shown. So the button stays in reach with the mirror off while a line has a reflection.
- The sides of a mesh are seldom exact reflections, and a line that was only reflected would sink into the other one. On the screen each of its places goes to the closest one of the surface that faces the same way (`services/shown_lines.py`), which keeps it on the right wall of a thin cloth. Where the other side has nothing within 4% of the size of the mesh, it stays where it is reflected. Looking from outside the mesh at once does not work: beside a crease or between two legs, what is closest from there is another part. It is a search over the mesh, so `flow_on_screen.py` keeps the last places until the mesh or a line changes; the cache holds numbers and no datablock, and `unregister` clears it. The view draws those places and the pen lands on them and erases them, so what is picked is what is seen.
- With the mirror on, quads are made on the side that is kept and reflected, so both sides of the result are alike: a line for one side counts only where it lies on the side that is kept. With the mirror off, the reflections of a line go to the engine as lines of their own, joined to it where they meet. A line that runs along the mirror is one line on it.
- The lines are a property of the original, in its own space: undo, copies and the `.blend` keep them, and they show over the result as well, where they can be changed before generating again. With them are saved eight vertices, chosen to span the mesh, and where they were. When a new origin or an applied transform moves all of them by one transform, the lines move by it too; when the mesh is sculpted they stay where they are.
- The lines on the screen stay on the graphics card from one frame to the next, because sending hundreds of them again slowed the view down: `_guides` in `ui/flow_view.py` is a cache of the drawing, cleared in `unregister`, and holds no datablock.
- Nothing holds an evaluated mesh between two moves of the mouse. Erasing or keeping a line changes the original, which frees it, so all the lines of a stroke that crossed a gap are laid on the surface before the first one is kept.

## Alternatives considered

### A second tool that turns a stroke across a limb into a ring

- **Pros:** one gesture for a joint.
- **Cons:** another button, and a guess about what is behind the stroke.
- **Why not:** a line drawn freely already does it. The loops of a limb close around it anyway (ADR 0010), so a stroke over the visible side sets where one of them lies.

### Lines that only say which way the rows run

- **Pros:** no waver of the hand reaches the mesh.
- **Cons:** the rows are free to end anywhere, and most were gone once the quads were few.
- **Why not:** it was the first version. A face with a ring around the eyes, the nose and the mouth came out with almost none of them.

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

The body and the head of a character, with the rings of an animator around the buttocks, the eyes, the nose, the folds beside it, the mouth and the chin, and the number of quads on Auto. The lines only turned the flow before and are held now. The first version of that kept twice as many extra quads beside them, which only made the mesh heavier:

| | Quads | Irregular vertices | Bends over 25° | Time |
|---|---|---|---|---|
| Head, before | 1,608 | 3.5% | 2.2% | 47 s |
| Head, first version | 2,290 | 2.8% | 1.4% | 44 s |
| Head, now | 1,740 | 2.8% | 2.7% | |
| Body, before | 3,952 | 4.2% | 3.1% | 44 s |
| Body, first version | 4,880 | 3.2% | 2.0% | 39 s |
| Body, now | 3,580 | 3.8% | 2.7% | |

Of 285 circles placed at random over eight meshes, three in four became loops. The others were mostly as wide as the limb they were on.

- **Positive:** the loops go where the animation needs them, at no cost in time.
- **Negative:** two lines closer than about two of the first quads cannot both have a row. Where rings meet at a tight corner, as at the ends of a mouth, the rows are pressed together. A mesh that is sculpted and only then gets a transform applied leaves its lines behind. A circle adds eight or so irregular vertices around it, as every inset does. Lines that ask for shapes a grid cannot take, such as a small star, add irregular vertices.

## How to undo

Remove `quads_beside`, `kept_quads`, `near` in `Flow`, `core/pen.py`, `flow_pen.py`, `flow_on_screen.py`, `services/flow_lines.py`, `services/shown_lines.py`, `services/surface_drawn.py`, `services/surface_loops.py` with the calls of `with_loops` and `with_mirrored_loops` in `retopology_steps.py`, `ui/flow_view.py` and the operators `draw_flow_line`, `aim_flow_pen` and `erase_flow_lines` with their shortcuts, the properties `lines`, `anchors`, `anchors_at`, `show_lines`, `flow_tool` and `pen_mirror`, the `FLOW` tab, `Drawing` in `runtime/retopology.py`, the `drawn` parameter of `design_flow`, the `rows` parameter of `coarsened`, and `reflow/by_hand.py`, `reflow/guides/hand_lines.py` and `circles.py`, `insets.py`, `squared.py` and `wrong.py` in `reflow/rings/` with their calls (ADR 0019).
