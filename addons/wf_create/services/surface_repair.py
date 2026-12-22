# Makes a mesh from anywhere a proper surface: at most two triangles on an edge, a single sheet at
# each vertex and every triangle facing the same side as its neighbours.
import numpy

from .surface_topology import connected_labels, face_normals, half_edges, surface_edges


def repaired(
    points: numpy.ndarray, triangles: numpy.ndarray, small: float
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # `small` is the outline, in the mesh's units, of a triangle that nobody will miss.
    triangles = _without_crowded_edges(triangles, _outlines(points, triangles) < small)
    points, triangles = _single_sheets(points, triangles)
    triangles = _without_crowded_edges(triangles, numpy.ones(len(triangles), dtype=bool))
    return points, _facing_one_side(points, triangles)


def _outlines(points: numpy.ndarray, triangles: numpy.ndarray) -> numpy.ndarray:
    corners = points[triangles]
    return numpy.linalg.norm(corners - numpy.roll(corners, -1, axis=1), axis=2).sum(axis=1)


def _without_crowded_edges(triangles: numpy.ndarray, expendable: numpy.ndarray) -> numpy.ndarray:
    # Where three walls meet there is no inside. The small triangles there go.
    while len(triangles):
        pairs = numpy.sort(half_edges(triangles), axis=1)
        _, edge, uses = numpy.unique(pairs, axis=0, return_inverse=True, return_counts=True)
        crowded = (uses[edge.reshape(-1)] > 2).reshape(-1, 3).any(axis=1) & expendable
        if not crowded.any():
            break
        triangles, expendable = triangles[~crowded], expendable[~crowded]
    return triangles


def _single_sheets(
    points: numpy.ndarray, triangles: numpy.ndarray
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Sheets that touch at one vertex, or at an edge still crowded, get vertices of their own.
    edges = surface_edges(triangles)
    one, other = 3 * edges.left + edges.left_corner, 3 * edges.right + edges.right_corner
    corner = numpy.arange(triangles.size)
    following = numpy.where(corner % 3 == 2, corner - 2, corner + 1)
    same_way = triangles.ravel()[one] == triangles.ravel()[other]
    label = connected_labels(
        triangles.size,
        numpy.concatenate((one, following[one])),
        numpy.concatenate(
            (
                numpy.where(same_way, other, following[other]),
                numpy.where(same_way, following[other], other),
            )
        ),
    )
    kept, renamed = numpy.unique(label, return_inverse=True)
    return points[triangles.ravel()[kept]], renamed.reshape(-1, 3)


def _facing_one_side(points: numpy.ndarray, triangles: numpy.ndarray) -> numpy.ndarray:
    # Every triangle stands for two, as it is and turned over; the ones that agree are connected.
    edges, count = surface_edges(triangles), len(triangles)
    left, right = edges.left, edges.right
    agree = triangles[left, edges.left_corner] != triangles[right, edges.right_corner]
    label = connected_labels(
        2 * count,
        numpy.concatenate((left, left + count)),
        numpy.concatenate(
            (numpy.where(agree, right, right + count), numpy.where(agree, right + count, right))
        ),
    )
    as_is, turned = label[:count], label[count:]
    # A strip with a single side connects both, and stays as it is.
    over = as_is > turned
    part = numpy.minimum(as_is, turned)
    _, areas = face_normals(points, triangles)
    turned_area = numpy.bincount(part, areas * over, count)
    over ^= (turned_area > numpy.bincount(part, areas, count) / 2)[part] & (as_is != turned)
    return numpy.where(over[:, None], triangles[:, ::-1], triangles)
