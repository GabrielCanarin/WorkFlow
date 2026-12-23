# The corners of the patches the surface is divided into. The program that fills them with quads
# takes three to six sides; tracing sometimes leaves a patch with fewer, which stops everything.
import math
from collections import defaultdict
from collections.abc import Sequence

from .quads import TriangleMesh, Vector3

_FEWEST = 3


def with_enough_corners(
    mesh: TriangleMesh, patches: Sequence[int], corners: Sequence[tuple[int, ...]]
) -> list[tuple[int, ...]]:
    # A patch that lacks corners gets them as far as possible from the others.
    borders = _borders(mesh, patches)
    return [_enough(mesh, borders[patch], marked) for patch, marked in enumerate(corners)]


def _borders(mesh: TriangleMesh, patches: Sequence[int]) -> dict[int, dict[int, int]]:
    # The vertex that follows each one around each patch.
    owners = {}
    for triangle, patch in zip(mesh.triangles, patches, strict=True):
        for start, end in zip(triangle, triangle[1:] + triangle[:1], strict=True):
            owners[start, end] = patch
    borders = defaultdict(dict)
    for (start, end), patch in owners.items():
        if owners.get((end, start)) != patch:
            borders[patch][start] = end
    return borders


def _enough(
    mesh: TriangleMesh, following: dict[int, int], marked: tuple[int, ...]
) -> tuple[int, ...]:
    kept = [vertex for vertex in dict.fromkeys(marked) if vertex in following]
    if len(kept) >= _FEWEST or not kept:
        return marked
    around = [kept[0]]
    while following[around[-1]] != kept[0] and len(around) < len(following):
        around.append(following[around[-1]])
    # A border in several pieces has no sides to speak of.
    if len(around) < max(len(following), _FEWEST):
        return marked
    while len(kept) < _FEWEST:
        kept.append(_farthest(mesh.vertices, around, kept))
    return tuple(kept)


def _farthest(vertices: Sequence[Vector3], around: list[int], corners: list[int]) -> int:
    walked, along = 0.0, []
    for vertex, following in zip(around, [*around[1:], around[0]], strict=True):
        along.append(walked)
        walked += math.dist(vertices[vertex], vertices[following])
    marks = [place for place, vertex in zip(along, around, strict=True) if vertex in corners]

    def apart(index: int) -> float:
        ways = [abs(along[index] - mark) for mark in marks]
        return min(min(way, walked - way) for way in ways)

    free = [index for index, vertex in enumerate(around) if vertex not in corners]
    return around[max(free, key=apart)]
