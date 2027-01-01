# The lines the user drew as the first guides of the rows: what the shape has for itself gives them
# room.
from collections.abc import Sequence

from ...services.polylines import Line
from ...services.surface_drawn import beside_guides, snapped, stretches
from ...services.surface_topology import triangle_tree
from ..measure import quad_side
from ..shape import Surface
from .drawn import Drawn, off_unlike
from .tracks import laid_evenly

# In quads: how far from the shape a line may be.
_ON_SHAPE = 1.0


def near_shape(lines: Sequence[Line], surface: Surface, count: int) -> list[Line]:
    # Without what runs away from it, like a line along a thin tube that is made apart.
    if not lines:
        return []
    quad = quad_side(surface.points, surface.triangles, count)
    walls = triangle_tree(surface.points, surface.triangles)
    return [
        part
        for line in lines
        for part in stretches(line, walls.nearest(line.points)[3] < _ON_SHAPE * quad)
    ]


def led_by_hand(found: Drawn, lines: Sequence[Line], surface: Surface, count: int) -> Drawn:
    # A line along a guide of the shape moves onto it.
    if not lines:
        return found
    quad = quad_side(surface.points, surface.triangles, count)
    walls = triangle_tree(surface.points, surface.triangles)
    even = [Line(laid_evenly(walls, line, quad), line.closed) for line in lines]
    own = [
        Line(walls.nearest(line.points)[0], line.closed)
        for line in snapped(even, found.lines, (), quad)
    ]
    found_lines, field, shared = (
        beside_guides(each, own, quad) for each in (found.lines, found.field, found.shared_field)
    )
    return Drawn(own + found_lines, own + field, off_unlike(own, surface, quad) + shared)
