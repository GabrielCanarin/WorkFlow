# The steps that hold the strong corners of the shape: the quads get thinner rows beside them, a row
# right on every rim and one last look for folds.
from collections.abc import Callable

import numpy
from mathutils.bvhtree import BVHTree

from ..core.mirror import part_quads
from .polylines import Line
from .step_files import Saved, lines_of, loaded, saved_lines
from .step_meshes import drawn_lines, painted_on, planes_of, side_of
from .surface_apart import walls_apart
from .surface_corners import bend_of, broad_corners, held, nearness, strong_corners
from .surface_drawn import on_part, on_the_side, rings_apart
from .surface_edged import edged
from .surface_loops import with_loops
from .surface_mirror import Seam, joined, one_side
from .surface_opened import opened
from .surface_reinforce import reinforced
from .surface_relief import without_relief
from .surface_rims import rims_among
from .surface_topology import Surface, triangle_tree

# The corners are read in the side of a quad of so many over the whole mesh, however many are asked
# for.
READ_IN = 12_000
# In those sides: the relief left out, and how far from a corner the plain shape keeps it whole and
# has none left.
_CALM, _KEPT, _GONE = 0.6, 1.0, 2.2


def corners(_dense_quads: int, clean: str, output: str) -> None:
    # The clean mesh again, with the relief left beside its corners.
    given = loaded(clean)
    detailed, triangles = given["detailed"], given["triangles"]
    shape, side = Surface.of(detailed, triangles), side_of((detailed, triangles), READ_IN)
    strong = strong_corners(shape, side)
    broad = broad_corners(shape, side, strong)
    plain = without_relief(shape, _CALM * side).points
    share = nearness(detailed, strong, side, _KEPT, _GONE)[:, None]
    given["points"] = plain + share * (detailed - plain)
    numpy.savez(output, **given | saved_lines("corner", [*strong, *broad]))


def reinforce(  # noqa: PLR0913, PLR0917 - the number of quads and the files
    most_quads: int, given: str, clean: str, corners: str, quads: str, output: str
) -> None:
    # The quads again, with thinner rows beside the corners.
    original, plain, whole, made = map(loaded, (given, clean, corners, quads))
    walls = triangle_tree(plain["detailed"], plain["triangles"])
    seats, bends, _ = _seats(whole)
    mesh, planes = one_side(made["points"], made["quads"], planes_of(original))
    firm = reinforced(
        *mesh, Seam.of(*mesh, planes), seats, bends, walls, part_quads(most_quads, planes)
    )
    painted_on(original, joined(firm.points, firm.quads, firm.seam), output)


def finish(
    _dense_quads: int, given: str, clean: str, corners: str, quads: str, output: str
) -> None:
    # The quads again, with a row right on every rim, loops in the small rings of the shape and no
    # wall in front of the one that hides it.
    original, plain, whole, made = map(loaded, (given, clean, corners, quads))
    (points, faces), planes = one_side(made["points"], made["quads"], planes_of(original))
    seam, read_in = Seam.of(points, faces, planes), _read_in(whole)
    seats, bends, real = _seats(whole)
    shape = Surface.of(whole["detailed"], whole["triangles"])
    rims = on_part(rims_among(seats, bends, shape, read_in), planes, read_in)
    walls = triangle_tree(plain["detailed"], plain["triangles"])
    points = edged(points, faces, rims, walls, seam.hold)
    small, drawn = drawn_lines(original, planes, read_in)
    rings = [line for line in lines_of(whole, "corner") if line.closed]
    own = rings_apart(rings, small + drawn, planes, real, read_in)
    points, faces, _ = with_loops(points, faces, on_the_side(own, planes)[0], real)
    seam = seam.reaching(len(points))
    points = opened(walls_apart(points, faces, seam.hold), faces, real, seam.hold)
    painted_on(original, joined(points, faces, seam), output)


CORNER_STEPS: tuple[Callable[..., None], ...] = (corners, reinforce, finish)


def _read_in(whole: Saved) -> float:
    return side_of((whole["points"], whole["triangles"]), READ_IN)


def _seats(whole: Saved) -> tuple[list[Line], list[float], BVHTree]:
    side, real = _read_in(whole), triangle_tree(whole["detailed"], whole["triangles"])
    seats = held(lines_of(whole, "corner"), real, side)
    return seats, [bend_of(line, real, side) for line in seats], real
