# The rim of a part where it was cut off: the cut went through the triangles wherever they were, and
# the engine lays too many quads along edges that are next to nothing.
import numpy

from ...services.surface_gaps import border_loops
from ...services.surface_topology import face_normals


def without_short_edges(
    points: numpy.ndarray, triangles: numpy.ndarray, room: float
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Vertices of a rim closer together than that become one, where no triangle is folded by it.
    names = _names(points, triangles, room)
    normals = face_normals(points, triangles)[0]
    while True:
        renamed = names[triangles]
        left = (renamed != numpy.roll(renamed, 1, axis=1)).all(axis=1)
        ways = (face_normals(points, renamed[left])[0] * normals[left]).sum(axis=1)
        folded = triangles[left][ways <= 0]
        folded = folded[names[folded] != folded]
        if not len(folded):
            break
        names[folded] = folded
    if (names == numpy.arange(len(points))).all():
        return points, triangles
    used, triangles = numpy.unique(renamed[left], return_inverse=True)
    return points[used], triangles.reshape(-1, 3)


def _names(points: numpy.ndarray, triangles: numpy.ndarray, room: float) -> numpy.ndarray:
    # By vertex the one it becomes.
    names = numpy.arange(len(points))
    for loop in border_loops(triangles):
        start = loop[0]
        for vertex in loop[1:]:
            near = numpy.linalg.norm(points[vertex] - points[start]) < room
            names[vertex] = start if near else vertex
            start = start if near else vertex
        if start != loop[0] and numpy.linalg.norm(points[start] - points[loop[0]]) < room:
            names[names == start] = loop[0]
    return names
