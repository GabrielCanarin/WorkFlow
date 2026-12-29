# The quads of a mesh that go through each other.
from ..services import surface_crossing
from .quad_mesh import QuadMesh


def crossing_quads(mesh: QuadMesh, since: int = 0) -> surface_crossing.Pairs:
    return surface_crossing.crossing_quads(mesh.points, mesh.quads, since)
