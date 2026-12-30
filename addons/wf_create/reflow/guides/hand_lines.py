# The lines the user drew as the first guides of the rows: what the shape has for itself gives them
# room.
from collections.abc import Sequence

from ...services.polylines import Line
from ...services.surface_drawn import beside_guides, snapped
from ...services.surface_topology import triangle_tree
from ..measure import quad_side
from ..shape import Surface
from .drawn import Drawn, off_unlike
from .tracks import laid_evenly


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
    lines, field, shared = (
        beside_guides(each, own, quad) for each in (found.lines, found.field, found.shared_field)
    )
    return Drawn(own + lines, own + field, off_unlike(own, surface, quad) + shared)
