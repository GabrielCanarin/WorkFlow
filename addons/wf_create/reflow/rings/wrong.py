# What may not get worse where a ring is laid.
from dataclasses import dataclass
from typing import Self

from ..faults import Faults, faults
from ..quad_mesh import QuadMesh
from .ground import Ground
from .measures import shapes_of

# As a cosine: a corner that faces farther away from the surface is turned.
_TURNED = 0.1


@dataclass(frozen=True)
class Wrong:
    faults: Faults
    # How many quads face away from the surface: a ring turned inside out has no fold of its own.
    turned: int

    @classmethod
    def of(cls, mesh: QuadMesh, ground: Ground) -> Self:
        facing = ground.walls.nearest(mesh.points[mesh.quads].mean(axis=1))[1]
        return cls(faults(mesh), int((shapes_of(mesh, facing).upright < _TURNED).sum()))

    def no_worse_than(self, other: Self) -> bool:
        return self.faults.no_worse_than(other.faults) and self.turned <= other.turned
