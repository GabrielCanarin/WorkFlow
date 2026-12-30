# Holds the border of a mesh on the border of the shape. Nothing else does: past the border of a
# flat sheet its nearest place lies in the plane of the quads, where they may slide.
from dataclasses import dataclass
from typing import Self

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
# In quads: a corner as near to a vertex as to its mate lies between both sides.
_AS_NEAR = 0.1


def with_hems(
    found: Followed, hems: Hems, mesh: QuadMesh, quad: float, mates: numpy.ndarray
) -> Followed:
    # The guides that are followed and the borders of the shape, each with the vertices on it.
    border = _Border.of(mesh, quad, mates)
    if not hems.lines or not len(border.vertices):
        return found
    first, lines = len(found.guides), [spaced(line, _STEP * quad) for line in hems.lines]
    owner = first + numpy.repeat(range(len(lines)), [len(line.points) for line in lines])
    places = point_tree(numpy.concatenate([line.points for line in lines]))
    nearest, away = places.nearest(mesh.points[border.vertices])
    near, on = away < _REACH * quad, {each: list(numbers) for each, numbers in found.on.items()}
    owners = owner[nearest[near]].tolist()
    for vertex, line in zip(border.vertices[near].tolist(), owners, strict=True):
        on.setdefault(vertex, []).append(line)
    for corner, both in zip(hems.corners, (first + hems.joined).tolist(), strict=True):
        vertex = border.at_corner(corner)
        if vertex is not None:
            on[vertex] = [*found.on.get(vertex, ()), *both]
    return Followed([*found.guides, *lines], on, found.edges)


@dataclass(frozen=True)
class _Border:
    # The vertices on the border of a mesh, and which of them have a single quad.
    vertices: numpy.ndarray
    single: numpy.ndarray
    # The places of all vertices in quads, the one across from each, and the length of a quad.
    points: numpy.ndarray
    mates: numpy.ndarray
    quad: float

    @classmethod
    def of(cls, mesh: QuadMesh, quad: float, mates: numpy.ndarray) -> Self:
        edges, uses = edge_uses(mesh.quads)
        vertices = numpy.unique(edges[uses == 1])
        quads_at = numpy.bincount(mesh.quads.ravel(), minlength=len(mesh.points))
        return cls(vertices, quads_at[vertices] == 1, mesh.points / quad, mates, quad)

    def at_corner(self, corner: numpy.ndarray) -> int | None:
        away = numpy.linalg.norm(self.points - corner / self.quad, axis=1)
        near = away[self.vertices] < _REACH
        if not near.any():
            return None
        near, single = self.vertices[near], self.single[near]
        vertex = int(near[(away[near] - _SINGLE * single).argmin()])
        mate = int(self.mates[vertex])
        # Held by one of the two it would pull the sides apart.
        between = mate not in (-1, vertex) and abs(away[mate] - away[vertex]) < _AS_NEAR
        return None if between else vertex
