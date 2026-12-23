# Lines saved on the original mesh, in its own space, together with where a few of its vertices
# were: a new origin or an applied transform moves those, and the lines go along.
from collections.abc import Sequence
from enum import Enum

import bpy
import numpy
from mathutils import Matrix

from .mesh_data import vertex_positions
from .polylines import Line

_ANCHORS = 8
# How far, on a mesh one unit large, the vertices may be from where one transform takes them all.
_MOVED_TOGETHER = 1e-4


class Kind(Enum):
    DRAWN = "lines"
    # Creases of the mesh that the quads do not follow.
    ERASED = "erased"


def read_lines(source: bpy.types.Object, kind: Kind = Kind.DRAWN) -> list[Line]:
    settings = source.wf_create_retopology
    saved = getattr(settings, kind.value)
    if not saved:
        return []
    moved = _movement(settings, source.data)
    return [Line(_places(line) @ moved[:3, :3].T + moved[:3, 3], line.closed) for line in saved]


def lines_in_engine(
    source: bpy.types.Object, to_local: Matrix, kind: Kind = Kind.DRAWN
) -> list[Line]:
    to_engine = numpy.array(to_local.inverted())
    return [
        Line(line.points @ to_engine[:3, :3].T + to_engine[:3, 3], line.closed)
        for line in read_lines(source, kind)
    ]


def store_lines(source: bpy.types.Object, lines: Sequence[Line], kind: Kind = Kind.DRAWN) -> None:
    # The anchors are one set for all of them, so the others are saved again where they are now.
    settings = source.wf_create_retopology
    kept = {other: read_lines(source, other) for other in Kind} | {kind: list(lines)}
    for each, saved in kept.items():
        _write(getattr(settings, each.value), saved)
    if any(kept.values()) and source.data.vertices:
        points = vertex_positions(source.data).astype(numpy.float64)
        settings.anchors = anchors = _apart(points)
        settings.anchors_at = points[anchors].ravel()


def _write(collection: bpy.types.bpy_prop_collection, lines: Sequence[Line]) -> None:
    collection.clear()
    for line in lines:
        saved = collection.add()
        saved.closed = line.closed
        for _ in line.points:
            saved.places.add()
        saved.places.foreach_set("place", line.points.astype(numpy.float32).ravel())


def _places(line: bpy.types.PropertyGroup) -> numpy.ndarray:
    places = numpy.empty((len(line.places), 3), dtype=numpy.float32)
    line.places.foreach_get("place", places.ravel())
    return places.astype(numpy.float64)


def _apart(points: numpy.ndarray) -> list[int]:
    # Four that span the mesh, or all of it that there is when it is flat, and four in between that
    # tell a transform from an edit.
    away = points - points.mean(axis=0)
    chosen = []
    for _ in range(4):
        farthest = int((away**2).sum(axis=1).argmax())
        chosen.append(farthest)
        if len(chosen) == 1:
            away = points - points[farthest]
            continue
        way = away[farthest] / (numpy.linalg.norm(away[farthest]) or 1.0)
        away = away - (away @ way)[:, None] * way
    between = _ANCHORS - len(chosen)
    return chosen + [share * len(points) // between for share in range(between)]


def _movement(settings: bpy.types.PropertyGroup, mesh: bpy.types.Mesh) -> numpy.ndarray:
    # The transform that took all the anchors from where they were, or none: an edited mesh keeps
    # its lines where they are.
    whole = numpy.eye(4)
    if not settings.is_property_set("anchors") or max(settings.anchors) >= len(mesh.vertices):
        return whole
    before = numpy.array(settings.anchors_at).reshape(-1, 3)
    after = numpy.array([mesh.vertices[anchor].co for anchor in settings.anchors])
    close = _MOVED_TOGETHER * float(numpy.ptp(after, axis=0).max())
    if numpy.allclose(before, after, rtol=0, atol=close):
        return whole
    given = numpy.hstack((before, numpy.ones((_ANCHORS, 1))))
    found = numpy.linalg.lstsq(given, after, rcond=1e-6)[0]
    if numpy.abs(given @ found - after).max() <= close:
        whole[:3] = found.T
    return whole
