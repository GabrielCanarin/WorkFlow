# Mends torn cloth without touching what is whole: every place that has the wall under it goes right
# back on it, and what was missing becomes a smooth patch that ends level with what is around it.
from collections.abc import Callable

import bpy
import numpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from .surface_seal import sealed
from .surface_topology import (
    connected_labels,
    counted_edges,
    grown,
    halves,
    neighbour_mean,
    quad_edges,
    quad_vertex_normals,
    triangle_tree,
)
from .surface_voxels import grown_and_shrunk

# In quads: the voxel of the mended surface, and how deep under it the wall may be.
_VOXEL, _DEEP = 0.3, 1.3
# In voxels: how far out of the wall it is made, so that thin cloth is not gone, and how far from
# there the look for the wall starts.
_OUT, _ABOVE = 0.8, 0.2
# As a cosine: how straight under the surface the end of a thin wall is. In voxels: how far from it
# the surface stays, so that its two sides do not meet.
_UNDER, _LEFT = 0.75, 0.15
# As a cosine: how far the wall may lean from the surface over it.
_LEAN = 0.4
# A part of the wall with a smaller share of the faces is a loose thread, and so is a bit of it with
# fewer vertices in the middle of a patch.
_THREAD, _BIT = 0.002, 100
# How many rounds the patches are solved for, first as a tight skin and then as a smooth one.
_TIGHT, _SMOOTH = 60, 120
_SOLVED = 1e-9


def mended(
    points: numpy.ndarray, triangles: numpy.ndarray, quad: float, scene: bpy.types.Scene
) -> tuple[numpy.ndarray, numpy.ndarray]:
    triangles = _without_threads(points, triangles)
    voxel = _VOXEL * quad
    skin, quads = grown_and_shrunk(
        *sealed(points, triangles, quad, scene), voxel, (_OUT * voxel,), scene
    )
    if not len(quads):
        return points, triangles
    edges = quad_edges(quads)
    wall = triangle_tree(points, triangles)
    places, found = _on_the_wall(skin, quad_vertex_normals(skin, quads), wall, quad)
    patch = grown(~found, edges)
    inner = edges[~patch[edges].any(axis=1)]
    bits = connected_labels(len(skin), inner[:, 0], inner[:, 1])
    patch |= numpy.bincount(bits, minlength=len(skin))[bits] < _BIT
    skin[~patch] = places[~patch]
    return _patched(skin, edges, patch), halves(quads)


def _without_threads(points: numpy.ndarray, triangles: numpy.ndarray) -> numpy.ndarray:
    edges, _ = counted_edges(triangles)
    part = connected_labels(len(points), edges[:, 0], edges[:, 1])[triangles[:, 0]]
    return triangles[numpy.bincount(part)[part] > _THREAD * len(triangles)]


def _on_the_wall(
    points: numpy.ndarray, normals: numpy.ndarray, wall: BVHTree, quad: float
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Where the wall is right under every point, and whether there is any.
    starts = (points + _ABOVE * _VOXEL * quad * normals).tolist()
    places, found = points.copy(), numpy.zeros(len(points), dtype=bool)
    for vertex, inwards in enumerate((-normals).tolist()):
        place, facing, _, _ = wall.ray_cast(starts[vertex], inwards, _DEEP * quad)
        if place is not None and facing.dot(Vector(inwards)) < -_LEAN:
            places[vertex], found[vertex] = place, True
            continue
        # Over the end of a thin wall that look goes past it, though the wall is right under.
        place, _, _, away = wall.find_nearest(points[vertex].tolist(), _DEEP * quad)
        if place is None:
            continue
        up = Vector(points[vertex].tolist()) - place
        if up.dot(Vector(inwards)) < -_UNDER * away:
            out = min(1.0, _LEFT * _VOXEL * quad / away)
            places[vertex], found[vertex] = place + out * up, True
    return places, found


def _patched(points: numpy.ndarray, edges: numpy.ndarray, patch: numpy.ndarray) -> numpy.ndarray:
    # The smooth skin is held by two rings of what is around it: their places and their lean.
    near = grown(patch, edges, 2)
    renamed = numpy.cumsum(near) - 1
    pairs = renamed[edges[near[edges].all(axis=1)]]
    if not len(pairs):
        return points
    degree = numpy.bincount(pairs.ravel(), minlength=int(near.sum()))[:, None]

    def tight(values: numpy.ndarray) -> numpy.ndarray:
        return degree * (values - neighbour_mean(values, pairs))

    def smooth(values: numpy.ndarray) -> numpy.ndarray:
        return tight(tight(values) / numpy.maximum(degree, 1))

    places, free = points[near], patch[near][:, None]
    places = _solved(tight, places, free, _TIGHT)
    points = points.copy()
    points[near] = _solved(smooth, places, free, _SMOOTH)
    return points


def _solved(
    pull: Callable[[numpy.ndarray], numpy.ndarray],
    places: numpy.ndarray,
    free: numpy.ndarray,
    rounds: int,
) -> numpy.ndarray:
    # Conjugate gradients, until nothing pulls on the free places any more.
    left = -pull(places) * free
    way, size = left.copy(), (left * left).sum()
    first = size
    for _ in range(rounds):
        if size <= _SOLVED * first:
            break
        pulled = pull(way) * free
        step = size / (way * pulled).sum()
        places, left = places + step * way, left - step * pulled
        before, size = size, (left * left).sum()
        way = left + size / before * way
    return places
