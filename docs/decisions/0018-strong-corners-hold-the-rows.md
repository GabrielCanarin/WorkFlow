# ADR 0018: Strong corners pull the rows together

- **Status:** Accepted
- **Date:** 2026-12-25

## Context

An artist puts rows closer together on both sides of a hard corner, so that it comes out where it is, and lets the corners lead all the other rows. Our quads were spread by the heat map and laid out on the plain shape (ADR 0016), where the step of a metal plate is gone. The rows crossed the frame of a visor or the rim of a lantern close to the corner, never on it.

The curvature shows those corners, and also every scratch and dent. Marks of use belong to the normal map: quads that follow them twist the rest.

## Decision

- **Tell a corner from a mark** (`services/surface_corners.py`). The lines where the surface bends most are read closer than the ones of ADR 0010, because the two corners of a plate are less than a quad apart. Both sides of a scratch are at the same height and face the same way, however deep it is. So a short line stays only when the surface turns or steps across it. A line longer than 18 quads is no scratch, and one shorter than 14 has to end beside another. Quads are here those of a mesh of 12,000.
- **Give the shape back its corners**. The clean step returns the relief to a band of about two quads beside each of them, and leaves it out everywhere else. The flow then sees the step of a plate as any other edge of the shape and runs along it. They are kept in `clean.npz`, so generating again does not look for them again.
- **Move rows, do not add them** (`services/surface_settle.py`). The rows that already run along a corner are found by walking straight on through the regular vertices (`services/surface_matched.py`). They slide onto it, the ones beside them come closer, and all the others are drawn straight and even. No vertex, edge or quad is added or taken out, so the flow stays as clean as it was. A move that would spoil a quad, or push one thin wall through another, is taken back.
- **Leave what the user drew alone**. The rows along a drawn line and the ones beside them stay where the flow put them (ADR 0013).
- **Do it twice**: on the dense quads, where the rows on the corners become the last ones worth taking out, and again on the few that are left.
- **Weigh the corners more, the rest less**. Beside a corner the wanted size is 0.7 of what it was and everywhere else a little more, so the number of quads stays the one asked for.

## Alternatives considered

### Hold an edge of the flow on every corner

- **Pros:** each corner gets its row for sure.
- **Cons:** the irregular vertices of a helmet went from 1.2% to 5.2%, and those of a boot from 3.4% to 11.3%.
- **Why not:** crooked rows are worse than a soft corner.

### Let the corners lead the flow like lines the user drew

- **Pros:** the rows run along every one of them.
- **Cons:** irregular vertices went from 1.2% to 1.5% on a helmet and from 1.4% to 2.0% on another. The rows of a head and a body slanted from one corner to the next.
- **Why not:** the plain flow, on a shape that has its corners back, came closer to straight and parallel rows.

### Cut new rows in along the corners afterwards

- **Pros:** a corner with no row beside it would get one.
- **Cons:** each new row needs irregular vertices where it ends, and none of the pieces measured got closer to its shape.
- **Why not:** it cost quads and gave nothing.

### A slider for how strong a corner has to be

- **Pros:** the user decides about each mark.
- **Cons:** the option for creases was tried and taken out, because nobody could tell what it did.
- **Why not:** it has to work by itself.

## Measured

The same pieces as in ADR 0016, before and after. The gap is the mean distance from the strong corners to the quads, in sides of a quad out of 12,000.

| Piece | Quads | Irregular vertices | Gap at the corners |
|---|---|---|---|
| Helmet, 3,000 asked for | 2,998 → 2,992 | 1.2% → 0.9% | 0.20 → 0.15 |
| Helmet, Auto | 1,998 → 2,222 | 1.4% → 1.1% | 0.23 → 0.14 |
| Boot | 2,586 → 2,957 | 3.2% → 3.2% | 0.16 → 0.13 |
| Lantern | 4,688 → 5,073 | 3.3% → 3.3% | 0.14 → 0.10 |
| Car | 2,882 → 3,076 | 3.2% → 3.0% | 0.17 → 0.14 |
| Sword | 3,540 → 3,748 | 1.6% → 1.9% | 0.13 → 0.10 |
| Head | 1,634 → 1,690 | 2.4% → 2.1% | 0.21 → 0.18 |
| Helmet with drawn lines | 2,956 → 3,274 | 1.8% → 1.6% | 0.21 → 0.16 |
| Body with drawn lines | 3,832 → 3,850 | 7.5% → 6.8% | 0.09 → 0.10 |

## Consequences

- **Positive:** the corners of plates, rims and frames come out where they are, with the rows close on both sides, with fewer irregular vertices than before on average.
- **Positive:** it works on any shape: nothing in it knows what the piece is.
- **Negative:** Auto lands on up to 15% more quads than before, because the shape it counts them for has its corners back.
- **Negative:** a corner no row runs along stays as soft as it was, and so do the soft folds of a body.
- **Negative:** a few faces of thin rims and wires still go through each other: up to 7 of 5,000 on a lantern.
- **Negative:** a scratch longer than 18 quads is taken for a corner.
- **Negative:** the last step takes some seconds more.

## How to undo

Remove the calls of `strong_corners`, `nearness` and `settled` from `retopology_steps.py`, with `surface_corners.py`, `surface_matched.py` and `surface_settle.py`.
