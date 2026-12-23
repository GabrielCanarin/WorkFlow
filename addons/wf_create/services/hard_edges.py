# Marks the edges of a mesh that turn more than an angle: sharp for the shading, creased for the
# Subdivision modifier.
from dataclasses import dataclass

import bpy
import numpy

_CREASE = "crease_edge"


@dataclass(frozen=True)
class HardEdges:
    angle: float
    sharp: bool = False
    crease: bool = False


def mark_hard_edges(mesh: bpy.types.Mesh, wanted: HardEdges) -> None:
    if not wanted.sharp and not wanted.crease:
        return
    hard = _turning_more(mesh, wanted.angle)
    if wanted.sharp:
        mesh.edges.foreach_set("use_edge_sharp", hard)
    if wanted.crease:
        creases = mesh.attributes.new(_CREASE, "FLOAT", "EDGE")
        creases.data.foreach_set("value", hard.astype(numpy.float32))
    mesh.update()


def _turning_more(mesh: bpy.types.Mesh, angle: float) -> numpy.ndarray:
    edge_of = numpy.empty(len(mesh.loops), dtype=numpy.int32)
    mesh.loops.foreach_get("edge_index", edge_of)
    corners = numpy.empty(len(mesh.polygons), dtype=numpy.int32)
    mesh.polygons.foreach_get("loop_total", corners)
    normals = numpy.empty(len(mesh.polygons) * 3, dtype=numpy.float32)
    mesh.polygons.foreach_get("normal", normals)

    order = numpy.argsort(edge_of, kind="stable")
    edges = edge_of[order]
    facing = normals.reshape(-1, 3)[numpy.repeat(numpy.arange(len(corners)), corners)[order]]
    shared = edges[1:] == edges[:-1]
    turned = (facing[1:] * facing[:-1]).sum(axis=1) < numpy.cos(angle)
    hard = numpy.zeros(len(mesh.edges), dtype=bool)
    hard[edges[1:][shared & turned]] = True
    return hard
