# Closed rows round the forms that stand out from a shape, laid into its finished quads. Where
# nothing comes out sound a form is left as it was, and both sides get the same.
from dataclasses import replace

from ..faults import faults
from ..guides.form import Form, Kind
from ..quad_mesh import QuadMesh
from ..shape import Shape
from .across import on_both_sides
from .busy import rings_round_busy
from .forms import Forms
from .ground import Ground, Relaid, tidy
from .swells import rings_round_swell


def ringed_forms(shape: Shape, mesh: QuadMesh, forms: Forms) -> QuadMesh:
    if not forms.found:
        return mesh
    ground, was = Ground(shape, forms), faults(mesh)
    for form in forms.found:
        relaid = _ringed(mesh, form, ground)
        if relaid is None:
            continue
        relaid = tidy(relaid)
        now = faults(relaid)
        if now.no_worse_than(was):
            mesh, was = relaid, now
    return mesh


def _ringed(mesh: QuadMesh, form: Form, ground: Ground) -> QuadMesh | None:
    first = _laid(mesh, form, ground)
    if first is None or ground.mirror is None or form.in_middle:
        return None if first is None else first.mesh
    both = on_both_sides(mesh, first, ground)
    if both is not None:
        return both
    second = _laid(first.mesh, _mirrored(form, ground), ground)
    return None if second is None else second.mesh


def _laid(mesh: QuadMesh, form: Form, ground: Ground) -> Relaid | None:
    lay = rings_round_swell if form.kind is Kind.SOFT else rings_round_busy
    return lay(mesh, form, ground)


def _mirrored(form: Form, ground: Ground) -> Form:
    return replace(
        form,
        middle=ground.mirrored(form.middle),
        facing=form.facing * [-1, 1, 1],
        ring=ground.mirrored(form.ring)[::-1],
        hold=form.hold[::-1],
    )
