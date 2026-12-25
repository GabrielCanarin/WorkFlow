# ADR 0015: A Retopology card, and one texture for both meshes

- **Status:** Accepted
- **Date:** 2026-12-24

## Context

ADR 0010 put retopology in a panel, because painting the heat map and drawing the flow happen on the model. Used on the canvas, that breaks the flow: someone who only wants a clean mesh with good defaults has to leave the canvas between 3D and Texture, piece by piece, and Play cannot do it.

A low poly also needs a texture. Painting it with the engine would double the slowest step, and the two meshes would not look the same, since the AI never paints twice alike.

## Decision

- A **Retopology card** takes a mesh and gives a mesh: 3D → Retopology → Texture. It has the few choices that need nothing to look at (Quads with its Auto, Detail, Smooth, Auto Mirror, Hard Edges) and no tool that works on the model. It is optional: a 3D card wired straight into a Texture card works as before.
- The card runs the same retopology as the panel (`operators/quads.py`). It writes its choices on the mesh, so the panel shows what was used and goes on from there. What was painted or drawn on the mesh still counts. Auto Mirror turns on each axis where the mesh matches its own reflection (ADR 0011).
- The high poly is never lost: it is only hidden, in its collection. The pointer on each card shows its own mesh and hides the other one.
- The engine paints the **high poly only**, once. Its maps are then copied to the low poly, with a normal map that carries the detail the quads lost. The Texture card runs the two jobs one after the other. When the high poly is painted already and only the low poly is new, the engine is not used at all.
- The copy is a bake in Cycles, on the processor, in the background Blender of ADR 0010 (`texture_worker.py`). The two meshes go to it in a `.blend` with nothing else, both in their own space, so it does not matter where either was moved. It gives back image files and, for a mesh without one, the UV.
- Baking and unwrapping exist only as operators. `bpy.ops` stays forbidden in `services/`; the worker is not one: it runs alone, in a Blender with no user.
- The rays start as far from the low poly as the two meshes are apart, measured on each pair, so thin walls do not catch the colour of the other side.
- On the canvas the stage comes between 3D and Texture, and Play runs it. Its number is 4, because saved canvases carry the numbers of the others.
- The Parts card has a **Low Poly** tick that puts a Retopology card in the flow of every new part. It is on by default, because taking the card out is one key: X and Delete run Blender's own Delete with Reconnect on the canvas, so the 3D card is wired straight to the Texture card.

## Alternatives considered

### Paint the low poly with the engine

- **Pros:** no copy.
- **Cons:** the engine sees less of the shape, so the paint is worse; whoever wants both meshes pays twice for two different textures.
- **Why not:** the copy takes seconds and is faithful.

### Bake in the user's Blender

- **Pros:** no file between the two.
- **Cons:** the bake needs the objects selected in a scene and the render engine changed, and blocks the window.
- **Why not:** it touches the user's scene and freezes it.

### Copy by nearest point with numpy

- **Pros:** no render engine.
- **Cons:** the normal map needs the tangents Blender uses, and 4 million points looked up in a million triangles are slow in Python.
- **Why not:** Cycles does both and comes with Blender.

## Consequences

- **Positive:** from an image to a light, textured mesh with one press of Play.
- **Negative:** the texture step of a piece with a low poly takes longer: 26 seconds for five 2K maps of a helmet with a million faces, on 4 cores.
- **Follow-up:** a mesh whose pieces are nearly in contact may catch the colour of its neighbour.
