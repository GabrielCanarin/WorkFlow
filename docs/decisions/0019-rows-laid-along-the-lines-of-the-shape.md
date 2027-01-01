# ADR 0019: The rows are laid again along the lines of the shape

- **Status:** Accepted
- **Date:** 2026-12-29

## Context

An artist lays rows of quads along the lines of a shape: rings round a limb, a row on the edge of a plate, columns that fall with a cloth. The retopology engine (ADR 0009) fills the same surface with good quads, but it decides by itself where its rows run. They cross a rim at an angle, wind through the whole mesh as one spiral, and end in irregular vertices where nothing in the shape asks for one. ADR 0018 puts close rows beside the strong corners afterwards. It cannot change where the rows go.

Three facts limit any answer:

- Telling the engine to follow every line it could makes the rest worse (ADR 0018). A few clean lines make it better.
- The engine is chaotic. A change of one part in a hundred million in the clean surface gives other quads in one place out of twenty, and moves the mark of the mesh by about two points.
- The user waits for the result, so a piece has to stay near one minute.

## Decision

The layer `addons/wf_create/reflow/` takes a mesh from its triangles to the final quads, with the engine in the middle. The steps, in order:

| Step | Folder | What it does |
|---|---|---|
| Surface | `services/`, `runtime/` | The surface is cleaned and its corner lines are found, as before (ADR 0016) |
| Thin tubes | `tubes/` | A wire, a rod or a peg of a few quads round is taken off and laid as closed rings of its own |
| Guides | `guides/` | The lines that lead the rows. A smooth shape with two alike sides gets a few strong ones, any other shape its corner lines: the strong ones first, weaker ones where there is room |
| Quads | the engine | It lays the first quads with the guides as if the user had drawn them (ADR 0013) |
| Rows | `rows/` | Openings and crossing walls are mended, irregular vertices taken out, the spiral is cut into rows, every guide without a row gets one, thin cloth is laid parallel to its hem |
| Polish | `polish/` | Small areas that hold more irregular vertices than they need are filled again. It stands only when the mark does not fall |
| Limbs | `limbs/` | A limb gets level closed rows and straight columns, where that takes irregular vertices away |
| Rings | `rings/` | Closed rows round what stands out softly or is small and busy, such as an eye or a knob, and round the small circles the user drew |
| Round bodies | `tubes/` | Only on a shape with thin tubes: what turns round an axis is laid as level rows, and the tubes come back |

Before the first step `sound.py` mends what the others count on: triangles that are there twice or face the other way, and the seams of an imported file, where one surface has two borders in one place.

A mesh of loose sheets, such as the panels of a car, goes through the same steps piece by piece:

- The pieces are laid out apart, a left one beside its right one, so that no step takes one for the other (`pieces.py`). They are worked in up to four groups at once, each in a process of its own (`groups.py`).
- A closed piece of two walls that nearly touch, such as a window, gets quads on its outer wall only. The other wall gets a copy of them, and a thin rim joins both where the walls do not meet (`panes.py`). A mesh that is nothing but such plates goes this way too. The nearest place on such a piece is on the wrong wall half of the time, and its quads came out crumpled.
- A loose piece no larger than a few quads, such as a screw, becomes a box of a few quads (`crumbs.py`). The engine gave each one dozens of quads, a third of all quads of a car of 266 pieces.
- Large triangles of a sheet are cut first: the engine reads the way of the rows from them. A closed shape gets small ones from its voxels.
- The border of the quads is held on the border of the sheet, with a vertex on each of its corners (`rows/hems.py`, `rows/held.py`).

These rules hold for all of them:

- **Everything comes from the shape.** No step knows what the piece is, and no number is made for one piece.
- **A step hands back the mesh it got when it wins nothing.** Folds, crossing walls and openings count before looks. A step that breaks raises an error. Only the path decides to go on without it, and it keeps the reason.
- **The same input gives the same mesh**, with any number of threads. No limit is a time: each one counts work.
- **Two alike sides get the same quads**, edit by edit. At the end the one side becomes the exact image of the other (`alike.py`). Between small quads, as on a finger, the nearest point across the mirror may be another one, so there the quads lead from each point to its image.
- **The slow parts are C++** in `retopology_engine/native/`, compiled into the library `reflow` (`.claude/rules/native.md`). It has no copy in Python: without the library the layer does not run.
- **It runs in a process of its own.** The Blender of the user starts `reflow_worker.py` through `runtime/reflow.py`. If the worker fails or a program crashes, `runtime/reflow.py` makes the quads as before this decision, and the reason stays beside the work folders.
- **The mesh of the older way can still win.** `verdict.py` counts how wrong the result is. When it is very wrong the older way makes one too, and the less wrong of both is handed over. A result with a hundred things wrong gets no second try, because that never mended one.

What the user asked for by hand goes through every step (`by_hand.py`). Where nobody painted or drew and the settings are as they are at first, none of it changes a quad.

- **The lines of the Flow tab** are the first guides, before those of the shape (`guides/hand_lines.py`). A line close to one of the shape moves onto it, and lines of the shape that run beside it go. The rows follow the way of a line. No row has to lie exactly on it. Of loose pieces a line leads only the one it lies on, and what is more than a quad away from the shape leads nothing.
- **A small circle**, such as one round an elbow or a knee, becomes a ring of edges at the end (`rings/circles.py`, with the loops of ADR 0013). A row has no room to turn round one with less than three quads from its middle to its edge, so such a circle does not lead the rows. One that is long, as wide as its limb, or round something that stands out, such as an ear, leads them like any other line, because a ring rarely finds room there. With a mirror, one that crosses it is made alike on both sides, and one that was drawn on each side counts once.
- **The quads round such a ring are even.** A ring could take the place of many patches of quads. Up to 40 of them are tried, each is evened until its quads are as square as their neighbours allow (`rings/squared.py`), and the one with the squarest quads stays (`rings/insets.py`). In the end the rows up to 14 from the rings are evened too, so that they come straight up to them. Edges of the shape stay where they are. Of 88 circles placed at random on a body, 98% became rings, and beside the first patch that fits the quad farthest from a square came three times closer to one.
- **The paint of the Heat Map** reaches the engine, and the steps after it keep the sizes that were painted (`sizes.py`, `rows/widths.py`). Without that the rows evened them out again. The engine changes the sizes less than it is asked to, so the rows are pulled to one and a half times what was painted. What counts is the painted size itself, and not how far it is from the map: a place painted evenly gets even quads, whatever the map found there. With Detail at zero every quad is alike and the paint changes nothing. The number of quads stays as asked: what one place gets more, the others get less.
- **Something asked for on one side only**, with the mirror off, changes that side only. The other side is made as if nothing was asked for, and its quads go to both. What was painted and five quads round a line are then filled in again (ADR 0017). Asked for on both sides, in different places, those places get quads of their own on each. When they and what differs in the shape itself are more than 15% of the surface, the whole mesh is made as one and no side is the image of the other.
- **Smooth** works on the finished quads, and **Hard Edges** marks them (ADR 0014).

A mesh with more than one mirror still takes the older way, because the layer makes only two sides alike.

## What was measured

The strict mark (`polish/marks.py`) goes from 0 to 100. It looks at the mesh patch by patch, the worst faults first: slanted and uneven quads, rows that wave, irregular vertices, guides without a row. It was compared on the same lines for both ways, when the steps were first put together:

| Piece | Older way | With the layer |
|---|---|---|
| Sword | 66.6 | 90.4 |
| Body | 64 | 80.1 |
| Boot | 53 | 77 |
| Head | 51 | 72.7 |
| Shorts | 43.7 | 62.1 |

None of these five had walls that cross. The mark was close to what people said about the same meshes, but not equal to it: rings round the eyes and the mouth made a head look better and its mark fall. So a change of the rows is also looked at.

Time on the computer of a user: 21 to 52 seconds for most pieces, 45 for a car of 49 parts and 52 for a necklace with an anchor. An armour of 18,500 quads takes 64 seconds and a lantern of 16,500 takes 71.

## Alternatives considered

### Every corner line leads the flow, however close to the next

- **Pros:** each line gets its row from the start.
- **Cons:** lines that lie close or cross pull the flow apart. On a helmet, all lines together were worse than six clean ones.
- **Why not:** a line that got no row is given one later, by small rebuilds round it that are judged there.

### Lay the areas of a shape one by one

- **What it is:** cut the shape into tubes, cloths, straps and discs, and fill each with a pattern of its own.
- **Pros:** the rows inside an area are calm.
- **Cons:** the areas meet badly: an armour got 77 folded quads and a dented collar.
- **Why not:** the pieces that were found did not match what a person sees either. Only tubes, limbs and thin sheets, which can be told from the shape for sure, are laid that way.

### Let an image model find the parts

- **Pros:** it knows what a belt or a buckle is.
- **Cons:** it needs the AI engine. The names came back vague or meant the same part twice, and one mask covered both a cloth and the plates beside it.
- **Why not:** the retopology has to work right after the plugin is installed (ADR 0009).

### Judge by the angles and sides of the quads alone

- **Pros:** simple, and known from other tools.
- **Cons:** a mesh with calmer rows can have more slanted quads. A head that was turned down had fewer of them.
- **Why not:** the mark also has to see rows, guides and irregular vertices.

### Faster compiler switches

- **Pros:** `-ffast-math` and joined operations save a little time.
- **Cons:** another compiler or processor gives other last digits, and so another mesh.
- **Why not:** on nine pieces the exact switches cost no quality.

### Do nothing

The rows keep crossing the lines of the shape, and the user straightens them by hand.

## Consequences

- **Positive:** rows follow the lines of the shape, close round limbs and forms, and hold fewer irregular vertices. Nothing has to be drawn for it.
- **Positive:** a failure costs time and not the result.
- **Negative:** a line on one side only, without a mirror, is followed less closely than one on both sides: about 80% of its way instead of 86 to 91%, because the quads round it have to meet the others.
- **Negative:** the layer is large, with its own C++, and there are two ways to a mesh to maintain.
- **Negative:** when the layer fails or its result is very wrong, both ways run and the user waits for both.
- **Negative:** pieces with very many quads take longer than one minute.
- **Negative:** loose hair, feathers and torn cloth gain little, because their lines are many and short.
- **Negative:** thin cloth is laid again only on a mesh without any open border.
- **Negative:** a few small systems are still solved by numpy, whose last digit depends on the processor. Where one of them decides, two computers can give slightly different meshes.
- **Negative:** the library needs a processor with AVX2. On an older one the older way makes the quads.

## How to revert

Remove `reflow/`, `reflow_worker.py` and `runtime/reflow.py` from `addons/wf_create/`, call `retopologize` of `runtime/retopology.py` where `retopologize_best` is called, and delete every file of `retopology_engine/native/` that is neither `engine_*.cpp` nor `solid_*.cpp`, nor a header one of those includes.
