# Marks the lines of edges where a mesh turns more than an angle: sharp for the shading, creased
# for the Subdivision modifier. A line goes on where it softens, and a dent makes none.
import bpy
import numpy

from .surface_topology import connected_labels, unit

_CREASE = "crease_edge"
# A line goes on while it turns by this share of the angle, if enough of it turns by the whole.
_SOFTER, _HARD_SHARE = 0.5, 0.25
# Two edges are of one line when they go this straight through their vertex.
_STRAIGHT = 0.6
# Shorter than this, in edges, a line has to reach others at both ends.
_SHORT = 4


def mark_hard_edges(mesh: bpy.types.Mesh, angle: float) -> None:
    turns, border = _turns(mesh)
    ends = numpy.empty(len(mesh.edges) * 2, dtype=numpy.int32)
    mesh.edges.foreach_get("vertices", ends)
    ends = ends.reshape(-1, 2)
    points = numpy.empty(len(mesh.vertices) * 3, dtype=numpy.float32)
    mesh.vertices.foreach_get("co", points)
    points = points.reshape(-1, 3)

    hard = turns > angle
    softer = numpy.flatnonzero(turns > _SOFTER * angle)
    line = _lines(points, ends[softer])
    share = numpy.bincount(line, hard[softer]) / numpy.maximum(numpy.bincount(line), 1)
    hard[softer[share[line] >= _HARD_SHARE]] = True
    hard = _without_scraps(points, ends, hard, border)

    mesh.edges.foreach_set("use_edge_sharp", hard)
    creases = mesh.attributes.new(_CREASE, "FLOAT", "EDGE")
    creases.data.foreach_set("value", hard.astype(numpy.float32))
    mesh.update()


def _turns(mesh: bpy.types.Mesh) -> tuple[numpy.ndarray, numpy.ndarray]:
    # How much the two faces of each edge turn, and which edges have only one.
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
    alike = (facing[1:] * facing[:-1]).sum(axis=1)[shared]
    turns = numpy.zeros(len(mesh.edges))
    turns[edges[1:][shared]] = numpy.arccos(numpy.clip(alike, -1, 1))
    return turns, numpy.bincount(edges, minlength=len(mesh.edges)) == 1


def _lines(points: numpy.ndarray, ends: numpy.ndarray) -> numpy.ndarray:
    # A number for each edge, the same along a line. At a vertex an edge goes on as the straightest
    # of the others, when that one would choose it too.
    count = len(ends)
    vertex = ends.T.ravel()
    order = numpy.argsort(vertex, kind="stable")
    vertex, edge = vertex[order], (order % count if count else order)
    away = unit(points[ends[:, 1]] - points[ends[:, 0]])
    away = numpy.concatenate((away, -away))[order]
    best, partner = numpy.full(len(vertex), _STRAIGHT), numpy.full(len(vertex), -1)
    for step in range(1, int(numpy.bincount(vertex).max(initial=0))):
        first = numpy.flatnonzero(vertex[step:] == vertex[:-step])
        second = first + step
        straight = -(away[first] * away[second]).sum(axis=1)
        for one, other in ((first, second), (second, first)):
            better = straight > best[one]
            best[one[better]], partner[one[better]] = straight[better], other[better]
    chosen = numpy.flatnonzero(partner >= 0)
    chosen = chosen[partner[partner[chosen]] == chosen]
    return connected_labels(count, edge[chosen], edge[partner[chosen]])


def _without_scraps(
    points: numpy.ndarray, ends: numpy.ndarray, hard: numpy.ndarray, border: numpy.ndarray
) -> numpy.ndarray:
    held = numpy.bincount(ends[hard].ravel(), minlength=len(points)) > 1
    held[ends[border]] = True
    kept = numpy.flatnonzero(hard)
    line = _lines(points, ends[kept])
    loose = numpy.bincount(line, ~held[ends[kept]].all(axis=1)) > 0
    scrap = loose & (numpy.bincount(line) < _SHORT)
    hard = hard.copy()
    hard[kept[scrap[line]]] = False
    return hard
