# Fast reads of mesh data through foreach_get, shared by the services that need vertex positions.
import bpy
import numpy


def vertex_positions(mesh: bpy.types.Mesh) -> numpy.ndarray:
    positions = numpy.empty(len(mesh.vertices) * 3, dtype=numpy.float32)
    mesh.vertices.foreach_get("co", positions)
    return positions.reshape(-1, 3)
