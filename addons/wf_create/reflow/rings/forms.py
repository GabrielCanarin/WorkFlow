# The forms that the ring step works on. They depend on the shape and the size of its quads only, so
# they can be looked for beside the engine.
from dataclasses import dataclass

from ..guides.form import Form
from ..guides.forms import forms
from ..measure import quad_side
from ..shape import Surface


@dataclass(frozen=True)
class Forms:
    # The length of a quad, and the x of the plane between two alike sides.
    quad: float
    mirror: float | None
    found: list[Form]


def soft_forms(surface: Surface, count: int) -> Forms:
    points, triangles = surface.points, surface.triangles
    quad = quad_side(points, triangles, count)
    mirror = None if surface.mirror is None else surface.mirror.place
    return Forms(quad, mirror, forms(points, triangles, quad, mirror))
