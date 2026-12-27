# ADR 0019: Plan the parts and the sizes first, and lay the quads out once

- **Status:** Accepted
- **Date:** 2026-12-27

## Context

An artist closes the holes, decides which side is the mould, splits the piece into parts, marks the rims and the corners, chooses how large the quads are, and only then fills the surface and checks it. Our flow did most of that, but not in that order:

- The engine laid out 12,000 quads or more and up to four of each five were taken out again. What was left came out in different sizes, with long quads and bent rows.
- The parts of a piece were not known. A sole or a frame was one crease among others, and lost its place to longer ones.
- The mesh was made in two ways and the better one was kept (ADR 0018). On a helmet the second way crumpled the rim at the back, and both together took longer.
- Nothing looked at the finished quads again, so a fold made by one of the last steps stayed.

## Decision

- **Decide the number of quads before they are laid out** (`laid_quads` in `core/quads.py`). The engine lays out 2.5 times the quads that stay, and never more than the dense number of ADR 0016. That number still decides how finely the shape is cleaned and its creases are read, and those with no room between quads this large are left out (`with_room_for` in `services/surface_lines.py`).
- **Split the shape into parts without AI** (`services/surface_split.py`). A part is what is left of the surface a quad and a quarter away from every strong corner, when it is at least 24 quads large. The parts grow back to the corners and meet on them, so a corner that stops short is closed over the gap. A division has at least 60% of its length on a corner. It guides the flow before every crease, and after the rims and what the user drew.
  - Only the corners of the plain shape divide it. A shallow seam or the edge of a belt is on the detailed one as well, and made divisions that crossed the piece.
  - A strip narrower than three quads between two divisions goes to the parts beside it. Two divisions so close cross each other, and the engine then drops both.
- **Keep the quads close to squares while they are taken out** (`services/surface_coarse.py`). An edge is never longer than 2.6 quads, which was only so in the second way. Where the heat map asks for sides more than 1.4 times the mean one it may be longer, or painted heat would hardly show.
- **End closer to the number asked for.** No row is taken out that leaves less than 95% of it.
- **Make the mesh in one way.** The plain quads with thinner rows beside the corners stay, and the quads that follow the corners from the start are gone.
- **Lay the finished quads on the shape with its relief** in every step, and not only in the first one. A groove narrower than about a quad is filled up to the calm depth around it (`with_shallow_notches` in `services/surface_clean.py`), because a vertex that falls into one leaves a tooth in a sole or a hem. What stands out, such as a rivet, stays whole.
- **Put a rim's row on it at once where it is crowded** (`services/surface_seated.py`). A row that cannot go there step by step gets its places along the rim, and the patch around it is laid out again. The rows of more important rims do not move.
- **Look at the quads one last time** (`services/surface_opened.py`). A patch around every fold is laid out again, wider each time, and put back on the surface as far as it stays open. A patch that would move more than one and a half quads is refused: it would pull the end of a waistband into the piece.
- **Close a hole on a sharp fold** (`services/surface_seal.py`). With the wall all the way around it the plug of ADR 0016 may be bent, and the wall may lean more. The end of a thin wall also stays where it was when a torn mesh is mended (`services/surface_mend.py`).

## Alternatives considered

### A segmentation model to split the parts

- **Pros:** on photographs of torn shorts SAM told the waistband, the pockets and the hems apart.
- **Cons:** it took 73 seconds to start and 5 to 11 for each photograph, it needs the name of every part, and a whole helmet came out as one.
- **Why not:** the button has to stay fast and work on anything.

### Divisions from every corner, also of the detailed shape

- **Pros:** more parts are found.
- **Cons:** the sole of a boot got two divisions a quad apart that crossed.
- **Why not:** the engine leaves crossed lines out, so the sole had none.

### Fill the grooves with a morphological closing

- **Pros:** a groove is gone completely.
- **Cons:** it left the surface around it rough.
- **Why not:** evening the depth out does not.

## Measured

Before is the version of ADR 0018. Two pieces at a time on four cores.

| Piece | Quads | Folded quads | Seconds |
|---|---|---|---|
| Boot | 3,156 | 0 | 71 |
| Helmet | 2,858 | 0 | 52 |
| Lantern | 5,636 | 0 | 75 |
| Character | 4,573 | 0, before 51 | 75 |
| Hat | 2,852 | 4, before 4 | 74 |
| Armour, 18,500 asked for | 20,707 | 0, before 16 | 339, before 415 |

| Small armour | 4,096 | 10, before 4 | 60 |
| Torn shorts | 2,403 | 37, before 14 | 130 |
| Torn dress | 6,047 | 21, before 40 | 170 |

## Consequences

- **Positive:** the quads of a piece are more alike, and the rows run straighter around soles, discs, collars and faces.
- **Positive:** the sole, the frame and the collar are lines of the plan and not luck.
- **Positive:** five services and their tests are gone.
- **Negative:** torn cloth is still uneven at the hem and between the legs, and the shorts have more folds than before, all hidden between the legs.
- **Negative:** small plates that hang from a belt lose a little of their detail.
- **Negative:** the engine is as chaotic as before, so a small change moves a piece a little either way.

## How to undo

Pass the dense number to `design_flow` in place of `laid_quads`, drop `corners` from `Asked`, and remove `surface_split.py`, `surface_seated.py` and `surface_opened.py` with their calls. The second way of ADR 0018 is in the history of `services/surface_follow.py`.
