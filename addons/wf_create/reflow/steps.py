# The steps between the mesh of the engine and the finished quads of a body.
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import astuple, dataclass

from .faults import faults
from .limbs.limbs import ringed_limbs
from .notes import Notes
from .polish.polish import polished
from .quad_mesh import QuadMesh
from .rings.circles import circled
from .rings.forms import Forms
from .rings.rings import ringed_forms
from .rows.close import borders_of
from .rows.straighten import least_wrong, straightened
from .shape import Shape


@dataclass(frozen=True)
class Body:
    shape: Shape
    mesh: QuadMesh
    # How many things are wrong with the mesh.
    wrong: int


def finished_body(shape: Shape, laid: QuadMesh, forms: Future[Forms], notes: Notes) -> Body:
    # laid: the mesh of the engine. The mesh after the last step that leaves nothing wrong.
    one_by_one = shape.as_laid(laid)
    steps: dict[str, Callable[[QuadMesh], QuadMesh]] = {
        "polish": lambda mesh: polished(shape, mesh),
        "limbs": lambda mesh: ringed_limbs(one_by_one, mesh),
        "rings": lambda mesh: ringed_forms(shape, mesh, forms.result()),
        "circles": lambda mesh: circled(shape, mesh),
    }
    stood = [laid]
    with notes.without("laying the rows again"):
        stood = [straightened(one_by_one, laid)]
    notes.add("rows laid again")
    for name, step in steps.items():
        with notes.without(name):
            after = step(stood[-1])
            if after is not stood[-1]:
                stood.append(after)
        notes.add(f"{name} done")
    borders = borders_of(shape)
    best = least_wrong(stood[::-1], borders)
    return Body(shape, best, sum(astuple(faults(best, borders))))
