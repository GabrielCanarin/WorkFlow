# Where a round brush on the screen lies on a mesh.
import bpy
import numpy
from bpy_extras import view3d_utils
from mathutils import Matrix

from .heat_paint import Dab
from .retopology import facing_in_engine

Eye = tuple[bpy.types.Region, bpy.types.RegionView3D]


def dab_under(
    seen: bpy.types.Object, to_local: Matrix, eye: Eye, place: tuple[float, float], pixels: float
) -> Dab | None:
    # `seen` is an evaluated object. Nothing where the brush is beside the mesh.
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
    # The engine sees the mesh one unit large, turned like the object.
    world_size = (to_world @ to_local).col[0].to_3d().length
    return Dab(
        numpy.array(to_local.inverted() @ where),
        facing_in_engine(numpy.array(normal), to_local),
        (edge - middle).length / world_size,
        1.0,
    )
