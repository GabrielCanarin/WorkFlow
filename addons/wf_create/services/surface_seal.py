# Mends a thin wall that came out of the AI in shreds, so that there is one surface to put quads on.
# Gaps are filled with voxels, the narrow ones first, and only where the filling is a thin plug from
# one side of the wall to the other: folds, sleeves and rims stay open.
from math import ceil

import bpy
import numpy
from mathutils import Vector

from .polylines import point_tree
from .surface_topology import (
    connected_labels,
    counted_edges,
    halves,
    neighbour_mean,
    quad_edges,
    quad_vertex_normals,
    triangle_tree,
    unit,
    vertex_sum,
)
from .surface_voxels import grown_and_shrunk, near_places

# A mesh is in shreds with more tunnels than this. A lantern has 33, a boot 14, a torn dress 900.
_TUNNELS = 100
# In quads: half the width of the gaps filled in each round. A wide one leaves smaller gaps where
# the wall bends, and those are for the narrow ones after it.
_REACHES = (1.2, 2.5, 5.0, 9.0, 14.0, 5.0, 2.5)
# A plug is in a tear when it is as flat as this, and when this much of the wall around it goes on
# the way the plug does. With the wall all the way around it any shape will do, and less of that.
_FLAT, _GOES_ON, _RING_GOES_ON = 0.55, 0.57, 0.5
# The share of the way around a plug that may be open when it is in a hole.
_LOOSE = 0.2
# As cosines: a side of a plug that faces out of it, and a wall that goes on the same way, also when
# it is all the way around the plug.
_SIDE, _SAME_WAY, _LEANS = 0.3, 0.5, 0.2
# How far around a plug the wall is looked at, in quads and at least in voxels: past the end of a
# thin wall, which goes the way of a plug from there to the next one. How many places it takes to
# tell.
_AROUND, _FEWEST, _FEW = 2.5, 3, 5
# The voxel, as a share of the reach but never under so many quads.
_VOXEL, _FINEST = 0.2, 0.35
# The skin of a filled gap stays this many voxels out, or a thin plug would be gone.
_SPARE = 0.6
# The thickest plug, in quads and as a share of the reach. A thicker one closes a sleeve.
_WALL, _BULGE = 1.0, 0.4
# In quads: half the width of the grooves filled beside a lace or an engraving, where no quad fits.
# A gap with no bottom this far down goes through, like the one between two legs, and stays, and a
# groove has to be this far from it, or it is only where that gap ends.
_GROOVE, _THROUGH, _KEPT_OPEN = 0.9, 8.0, 1.5
# As a cosine: how far the bottom of a groove may lean.
_BOTTOM = 0.4
_CALM = 3
# In voxels: how much of a groove is there to fill at all, and how far a plug goes past the gap,
# to be one with the wall around it.
_SOME, _OVERLAP = 0.8, 2.5
# In voxels: how far out the look for the wall starts, how far in it ends, and how deep a second
# look starts.
_ABOVE, _BELOW, _INSIDE = 0.9, 1.0, 0.3


def is_shredded(points: numpy.ndarray, triangles: numpy.ndarray) -> bool:
    edges, _ = counted_edges(triangles)
    used = numpy.unique(triangles)
    parts = len(numpy.unique(connected_labels(len(points), edges[:, 0], edges[:, 1])[used]))
    return parts - (len(used) - len(edges) + len(triangles)) / 2 > _TUNNELS


def sealed(
    points: numpy.ndarray, triangles: numpy.ndarray, quad: float, scene: bpy.types.Scene
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The plugs are closed solids laid over the mesh. The voxels that come next make one of both.
    mesh = points, triangles
    for reach in _REACHES:
        plugs = _plugs_of(mesh, quad, reach, scene)
        if plugs is not None:
            mesh = _with(mesh, plugs)
    return mesh


def _plugs_of(
    given: tuple[numpy.ndarray, numpy.ndarray], quad: float, reach: float, scene: bpy.types.Scene
) -> tuple[numpy.ndarray, numpy.ndarray] | None:
    # What fills the tears up to twice this wide.
    voxel = quad * max(_VOXEL * reach, _FINEST)
    offsets = (reach * quad, _SPARE * voxel - reach * quad)
    filled, quads = grown_and_shrunk(*given, voxel, offsets, scene)
    if not len(quads):
        return None
    plugs, bare = _plugs(given, (filled, quads), voxel, quad * (_WALL + _BULGE * reach))
    if plugs.any():
        around = max(_FEWEST, ceil(_AROUND * quad / voxel))
        plugs = _in_tears(filled, quads, plugs, _ringed(quads, plugs, bare), around)
    if not plugs.any():
        return None
    patch, sides = near_places(filled, halves(quads), filled[plugs], _OVERLAP * voxel, voxel, scene)
    return patch, halves(sides)


def _with(
    mesh: tuple[numpy.ndarray, numpy.ndarray], other: tuple[numpy.ndarray, numpy.ndarray]
) -> tuple[numpy.ndarray, numpy.ndarray]:
    return (
        numpy.concatenate((mesh[0], other[0])),
        numpy.concatenate((mesh[1], other[1] + len(mesh[0]))),
    )


def without_grooves(
    points: numpy.ndarray, triangles: numpy.ndarray, quad: float, scene: bpy.types.Scene
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # Fills what is too narrow for a quad and has a bottom, and nothing else.
    voxel = _FINEST * quad
    offsets = (_GROOVE * quad, -_GROOVE * quad)
    filled, quads = grown_and_shrunk(points, triangles, voxel, offsets, scene)
    if not len(quads):
        return points, triangles
    wall = triangle_tree(points, triangles)
    ways, edges = -quad_vertex_normals(filled, quads), quad_edges(quads)
    # The lid over a gap is only a few voxels wide, and a small lean would hit the side of it.
    for _ in range(_CALM):
        ways = unit(neighbour_mean(ways, edges))
    above = (filled - _ABOVE * voxel * ways).tolist()
    start = _ABOVE * voxel
    through = numpy.zeros(len(filled), dtype=bool)
    grooves = through.copy()
    for vertex, inwards in enumerate(ways.tolist()):
        _, facing, _, depth = wall.ray_cast(above[vertex], inwards, start + _THROUGH * quad)
        through[vertex] = facing is None
        # A look that only grazes a side of the gap has not found its bottom.
        grooves[vertex] = (
            facing is not None
            and depth > start + _SOME * voxel
            and abs(facing.dot(Vector(inwards))) > _BOTTOM
        )
    if through.any():
        grooves[grooves] = _far_from(filled[grooves], filled[through], _KEPT_OPEN * quad)
    if not grooves.any():
        return points, triangles
    patch, sides = near_places(
        filled, halves(quads), filled[grooves], _OVERLAP * voxel, voxel, scene
    )
    return _with((points, triangles), (patch, halves(sides)))


def _far_from(places: numpy.ndarray, others: numpy.ndarray, reach: float) -> numpy.ndarray:
    tree = point_tree(others)
    return numpy.array([tree.find(place)[2] > reach for place in places.tolist()], dtype=bool)


def _plugs(
    given: tuple[numpy.ndarray, numpy.ndarray],
    filled: tuple[numpy.ndarray, numpy.ndarray],
    voxel: float,
    thickest: float,
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The vertices of the filled surface from where a look inwards leaves on the other side without
    # ever meeting the given one.
    points, quads = filled
    wall, skin = triangle_tree(*given), triangle_tree(points, halves(quads))
    normals = quad_vertex_normals(points, quads)
    above = (points + _ABOVE * voxel * normals).tolist()
    inside = (points - _INSIDE * voxel * normals).tolist()
    through = numpy.zeros(len(points), dtype=bool)
    bare = numpy.ones(len(points), dtype=bool)
    for vertex, inwards in enumerate((-normals).tolist()):
        if wall.ray_cast(above[vertex], inwards, (_ABOVE + _BELOW) * voxel)[0] is not None:
            bare[vertex] = False
            continue
        out = skin.ray_cast(inside[vertex], inwards, thickest)[3]
        if out is not None:
            reach = out + (_ABOVE + _INSIDE + _BELOW) * voxel
            through[vertex] = wall.ray_cast(above[vertex], inwards, reach)[0] is None
    return through, bare


def _ringed(quads: numpy.ndarray, plugs: numpy.ndarray, bare: numpy.ndarray) -> numpy.ndarray:
    # The plugs with the wall all the way around them. One between two legs is open at its ends.
    edges, count = quad_edges(quads), len(plugs)
    inner = edges[plugs[edges].all(axis=1)]
    label = connected_labels(count, inner[:, 0], inner[:, 1])
    rim = edges[plugs[edges].sum(axis=1) == 1]
    inside = plugs[rim[:, 0]]
    whose, beside = label[numpy.where(inside, *rim.T)], numpy.where(inside, *rim.T[::-1])
    met = numpy.bincount(whose, minlength=count)
    open_there = numpy.bincount(whose, bare[beside], count)
    ringed = (met > 0) & (open_there <= _LOOSE * met)
    return plugs & ringed[label]


def _in_tears(
    points: numpy.ndarray,
    quads: numpy.ndarray,
    plugs: numpy.ndarray,
    ringed: numpy.ndarray,
    around: int,
) -> numpy.ndarray:
    # The plugs with the wall going on around them. The wall around a cuff, or around the gap
    # between two legs, runs across the plug. In a ring of wall it may lean more: on a
    # sharp fold both sides of a hole do.
    normals, edges = quad_vertex_normals(points, quads), quad_edges(quads)
    inner = edges[plugs[edges].all(axis=1)]
    label = connected_labels(len(points), inner[:, 0], inner[:, 1])
    _, own = numpy.unique(label[plugs], return_inverse=True)
    plug = numpy.full(len(points), -1)
    plug[plugs] = own
    spread, axes = numpy.linalg.eigh(
        vertex_sum(
            own.max() + 1, own, (normals[plugs, :, None] * normals[plugs, None]).reshape(-1, 9)
        ).reshape(-1, 3, 3)
    )
    in_ring = numpy.zeros(len(spread), dtype=bool)
    in_ring[own] = ringed[plugs]
    goes_on = numpy.where(in_ring, _RING_GOES_ON, _GOES_ON)
    same_way = numpy.where(in_ring, _LEANS, _SAME_WAY)
    kept = in_ring | (spread[:, 2] >= _FLAT * spread.sum(axis=1))
    beside, looked = _Beside(len(points), edges), numpy.zeros(len(kept), dtype=bool)
    for way in (1, -1):
        along = way * axes[:, :, 2]
        side = numpy.flatnonzero(plugs)[(normals[plugs] * along[own]).sum(axis=1) > _SIDE]
        told = numpy.bincount(plug[side], minlength=len(kept)) >= _FEW
        looked |= told
        side = side[told[plug[side]]]
        whose, near = beside.reached(plug[side], side, around)
        out = plug[near] != whose
        whose, near = whose[out], near[out]
        same = (normals[near] * along[whose]).sum(axis=1) > same_way[whose]
        count = numpy.bincount(whose, minlength=len(kept))
        kept &= (count == 0) | (numpy.bincount(whose, same, len(kept)) > goes_on * count)
    found = numpy.zeros(len(points), dtype=bool)
    found[plugs] = (kept & looked)[own]
    return found


class _Beside:
    # The vertices beside each one, one after the other.
    def __init__(self, count: int, edges: numpy.ndarray) -> None:
        both = numpy.concatenate((edges, edges[:, ::-1]))
        self._others = both[numpy.argsort(both[:, 0], kind="stable"), 1]
        self._degree = numpy.bincount(both[:, 0], minlength=count)
        self._first = numpy.cumsum(self._degree) - self._degree
        self._count = count

    def reached(
        self, plug: numpy.ndarray, vertices: numpy.ndarray, rounds: int
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        # What is around the vertices of each plug, each plug on its own.
        found = plug * self._count + vertices
        for _ in range(rounds):
            vertices = found % self._count
            degree = self._degree[vertices]
            step = numpy.arange(degree.sum()) - numpy.repeat(numpy.cumsum(degree) - degree, degree)
            beside = self._others[numpy.repeat(self._first[vertices], degree) + step]
            plugs = numpy.repeat(found - vertices, degree)
            found = numpy.unique(numpy.concatenate((found, plugs + beside)))
        return found // self._count, found % self._count
