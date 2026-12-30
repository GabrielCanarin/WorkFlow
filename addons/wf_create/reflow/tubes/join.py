# The tubes back beside the finished body. An end that does not reach into the body is led on along
# its own line until it does.
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from ..quad_mesh import QuadMesh
from .lay import LaidTube, faults_of

# In quads: how deep all of an end lies under the skin of the body, and how far it is led on.
_UNDER, _LONGEST, _STEP = 0.05, 3.0, 0.15
# How much an end leans from its own way towards the nearest wall.
_LEANING = (0.0, 0.35, 0.7)
# Of a tube with fewer points only the end that is nearer to the body belongs in it.
_SHORT = 60


@dataclass(frozen=True)
class _End:
    points: numpy.ndarray
    middle: numpy.ndarray
    # The one the tube has there.
    way: numpy.ndarray


@dataclass(frozen=True)
class JoinedTubes:
    mesh: QuadMesh
    # By quad the number of its tube, from one on; zero for the body.
    tubes: numpy.ndarray


def joined(body: QuadMesh, tubes: Sequence[LaidTube], quad: float) -> JoinedTubes:
    skin = BVHTree.FromPolygons(body.points.tolist(), body.quads.tolist())
    pieces = [body, *(_led_into(tube, skin, quad).mesh for tube in tubes)]
    first = numpy.cumsum([0, *(len(piece.points) for piece in pieces)])
    quads = [piece.quads + start for piece, start in zip(pieces, first, strict=False)]
    points = numpy.concatenate([piece.points for piece in pieces])
    counts = [len(piece.quads) for piece in pieces]
    return JoinedTubes(
        QuadMesh(points, numpy.concatenate(quads)), numpy.repeat(numpy.arange(len(pieces)), counts)
    )


def _led_into(tube: LaidTube, skin: BVHTree, quad: float) -> LaidTube:
    points = tube.mesh.points
    ends = _ends_of(tube)
    depths = [_depths(skin, points[end.points], quad) for end in ends]
    nearer = numpy.argmax([each.max() for each in depths])
    for at, end in enumerate(ends):
        if depths[at].min() > _UNDER or (len(points) < _SHORT and at != nearer):
            continue
        moved = _moved_under(points[end.points], end, skin, quad)
        if moved is None:
            continue
        led = tube.mesh.points.copy()
        led[end.points] = moved
        mesh = replace(tube.mesh, points=led)
        if faults_of(mesh) <= faults_of(tube.mesh):
            tube = replace(tube, mesh=mesh)
    return tube


def _ends_of(tube: LaidTube) -> list[_End]:
    ends = []
    for end, before in tube.ends():
        middle = tube.mesh.points[end[: tube.columns]].mean(axis=0)
        way = middle - tube.mesh.points[before].mean(axis=0)
        ends.append(_End(end, middle, way / (numpy.linalg.norm(way) + 1e-30)))
    return ends


def _depths(skin: BVHTree, places: numpy.ndarray, quad: float) -> numpy.ndarray:
    # In quads, how far under the skin of the body each place is.
    depths = []
    for place in map(Vector, places.tolist()):
        found, way, _, _ = skin.find_nearest(place)
        depths.append((found - place).dot(way) / quad)
    return numpy.array(depths)


def _moved_under(
    points: numpy.ndarray, end: _End, skin: BVHTree, quad: float
) -> numpy.ndarray | None:
    _, facing, _, _ = skin.find_nearest(end.middle.tolist())
    for leaning in _LEANING:
        ahead = end.way * (1 - leaning) - numpy.array(facing) * leaning
        ahead /= numpy.linalg.norm(ahead)
        for far in numpy.arange(_STEP, _LONGEST + _STEP / 2, _STEP):
            moved = points + ahead * far * quad
            if _depths(skin, moved, quad).min() > _UNDER:
                return moved
    return None
