# The finish where rows were laid again, fading out over the rows round them. What makes a fold or
# lets two walls cross goes back.
import numpy

from ...services.polylines import point_tree
from ...services.surface_topology import grown
from ..crossing import crossing_quads
from ..native import folded_points, nearest_index
from ..quad_mesh import QuadMesh, edges_of, median_edge
from ..rows.finish import finished
from ..shape import Shape

# A vertex this close to where one was before was not laid.
_SAME_PLACE = 1e-9
# What the finish has to see: so many rings of quads round the new ones and round the walls that are
# this close to them, in quads.
_ROUND_NEW, _CLOSE, _ROUND_WALLS = 11, 1.5, 2
# On a part the places come out a little different, so that has to save so many quads.
_WORTH_A_PART = 6000
# The rows from the new ones on which the finish fades out.
_FADE = 5
# What has to go back goes halfway at first, with the vertices beside it after some rounds and all
# the way at last.
_BACK_ROUNDS, _HALFWAY, _ALONE = 14, 9, 4


def eased(shape: Shape, before: QuadMesh, after: QuadMesh) -> QuadMesh:
    new = _new_vertices(before, after)
    if not new.any():
        return after
    share = _share(new, edges_of(after.quads))
    return _without_faults(after, _finished_round(shape, after, new), share)


def _new_vertices(before: QuadMesh, after: QuadMesh) -> numpy.ndarray:
    places = point_tree(before.points)
    away = [places.find(point)[2] for point in after.points.tolist()]
    return numpy.array(away) >= _SAME_PLACE


def _finished_round(shape: Shape, mesh: QuadMesh, new: numpy.ndarray) -> numpy.ndarray:
    # Where the finish wants the vertices, of a large mesh only those it has to see.
    edge = median_edge(mesh)
    seen = _seen(shape, mesh, new, edge)
    if (~seen).sum() <= _WORTH_A_PART:
        seen, edge = numpy.ones(len(mesh.quads), dtype=bool), None
    used, quads = numpy.unique(mesh.quads[seen], return_inverse=True)
    part = QuadMesh(mesh.points[used], quads.reshape(-1, 4))
    points = mesh.points.copy()
    points[used] = finished(shape, part, part_of=edge).points
    return points


def _seen(shape: Shape, mesh: QuadMesh, new: numpy.ndarray, edge: float) -> numpy.ndarray:
    # The new rows with what lies round them, the walls close by and the same on the other side.
    near = numpy.unique(mesh.quads[_quads_round(mesh.quads, new, _ROUND_NEW)])
    places = [mesh.points[near]]
    if shape.mirror is not None:
        places.append(shape.mirrored(places[0]))
    places = numpy.concatenate(places)
    away = places[nearest_index(places, mesh.points)] - mesh.points
    close = numpy.linalg.norm(away, axis=1) < _CLOSE * edge
    return _quads_round(mesh.quads, close, _ROUND_WALLS)


def _quads_round(quads: numpy.ndarray, vertices: numpy.ndarray, rings: int) -> numpy.ndarray:
    # The quads within so many rings of these vertices.
    vertices = vertices.copy()
    for _ in range(rings):
        vertices[quads[vertices[quads].any(axis=1)]] = True
    return vertices[quads].any(axis=1)


def _share(new: numpy.ndarray, pairs: numpy.ndarray) -> numpy.ndarray:
    # How much of the finish each vertex takes: all of it on the new rows, less on each further one.
    share, reached = new.astype(float), new
    for row in range(1, _FADE):
        after = grown(reached, pairs)
        share[after & ~reached] = 1 - row / _FADE
        reached = after
    return share


def _without_faults(laid: QuadMesh, wanted: numpy.ndarray, share: numpy.ndarray) -> QuadMesh:
    pairs, share = edges_of(laid.quads), share.copy()
    crossed, folded = crossing_quads(laid), folded_points(laid)
    points = laid.points + (wanted - laid.points) * share[:, None]
    for number in range(_BACK_ROUNDS):
        mesh = QuadMesh(points, laid.quads)
        spoiled = folded_points(mesh) & ~folded
        crossing = [quad for pair in crossing_quads(mesh) - crossed for quad in pair]
        spoiled[laid.quads[crossing]] = True
        if not spoiled.any():
            break
        if number >= _ALONE:
            spoiled = grown(spoiled, pairs)
        share[spoiled] *= 0.5 if number < _HALFWAY else 0
        points = laid.points + (wanted - laid.points) * share[:, None]
    return QuadMesh(points, laid.quads)
