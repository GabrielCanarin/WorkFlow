# Where a brush or a pen on the screen lies on a mesh.
from dataclasses import dataclass

import bpy
import numpy
from bpy_extras import view3d_utils
from mathutils import Matrix, Vector

from .heat_paint import Dab
from .retopology import facing_in_engine

Eye = tuple[bpy.types.Region, bpy.types.RegionView3D]


@dataclass(frozen=True)
class Spot:
    # On the mesh under the brush, in its own space.
    place: Vector
    normal: Vector
    # How far, in the scene, the pixels asked for reach there.
    reach: float


def spot_under(
    seen: bpy.types.Object, eye: Eye, place: tuple[float, float], pixels: float
) -> Spot | None:
    # `seen` is an evaluated object. Nothing where the mouse is beside the mesh.
    to_world = seen.matrix_world
    to_object = to_world.inverted()
    origin = to_object @ view3d_utils.region_2d_to_origin_3d(*eye, place)
    ahead = to_object.to_3x3() @ view3d_utils.region_2d_to_vector_3d(*eye, place)
    hit, where, normal, _ = seen.ray_cast(origin, ahead)
    if not hit:
        return None
    depth = to_world @ where
    middle, edge = (
        view3d_utils.region_2d_to_location_3d(*eye, spot, depth)
        for spot in (place, (place[0] + pixels, place[1]))
    )
    return Spot(where, normal, (edge - middle).length)


def dab_under(
    seen: bpy.types.Object, to_local: Matrix, eye: Eye, place: tuple[float, float], pixels: float
) -> Dab | None:
    spot = spot_under(seen, eye, place, pixels)
    if spot is None:
        return None
    # The engine sees the mesh one unit large, turned like the object.
    world_size = (seen.matrix_world @ to_local).col[0].to_3d().length
    return Dab(
        numpy.array(to_local.inverted() @ spot.place),
        facing_in_engine(numpy.array(spot.normal), to_local),
        spot.reach / world_size,
        1.0,
    )
