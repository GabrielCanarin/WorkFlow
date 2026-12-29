# Holds the border of a mesh on the border of the shape. Nothing else does: past the border of a
# flat sheet its nearest place lies in the plane of the quads, where they may slide.
import numpy

from ...services.polylines import point_tree
from ..quad_mesh import QuadMesh, edge_uses
from .followed import Followed
from .guide_places import spaced
from .hems import Hems

# In quads: the step between the places of a border, and how far from it a vertex is held there.
_STEP, _REACH = 0.12, 1.2
# In quads: how much farther away a vertex of a single quad may be and still become the corner.
_SINGLE = 0.5


def with_hems(found: Followed, hems: Hems, mesh: QuadMesh, quad: float) -> Followed:
    # The guides that are followed and the borders of the shape, each with the vertices on it.
    edges, uses = edge_uses(mesh.quads)
    border = numpy.unique(edges[uses == 1])
    if not hems.lines or not len(border):
        return found
    first, lines = len(found.guides), [spaced(line, _STEP * quad) for line in hems.lines]
    owner = first + numpy.repeat(range(len(lines)), [len(line.points) for line in lines])
    places = point_tree(numpy.concatenate([line.points for line in lines]))
    nearest, away = places.nearest(mesh.points[border])
    on = {vertex: list(numbers) for vertex, numbers in found.on.items()}
    near = away < _REACH * quad
    for vertex, line in zip(border[near].tolist(), owner[nearest[near]].tolist(), strict=True):
        on.setdefault(vertex, []).append(line)
    of_one_quad = numpy.bincount(mesh.quads.ravel(), minlength=len(mesh.points))[border] == 1
    for corner, both in zip(hems.corners, first + hems.joined, strict=True):
        away = numpy.linalg.norm(mesh.points[border] - corner, axis=1) / quad
        chosen = int((away - _SINGLE * of_one_quad).argmin())
        if away[chosen] < _REACH:
            vertex = int(border[chosen])
            on[vertex] = [*found.on.get(vertex, ()), *both.tolist()]
    return Followed([*found.guides, *lines], on, found.edges)
