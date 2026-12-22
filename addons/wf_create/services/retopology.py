# Reads the mesh to rebuild and puts the finished quads in its place. The engine sees the mesh as
# it stands in the scene, modifiers and scale included, centred and one unit large.
from collections.abc import Sequence
from dataclasses import dataclass

import bpy
import numpy
from mathutils import Matrix, Vector

from ..core import contract
from ..core.mirror import AXES, BELOW_AT_FIRST, Plane, mirrors_itself
from .importer import ensure_collection
from .mesh_data import triangle_corners, vertex_positions
from .symmetry import matches


@dataclass(frozen=True)
class SourceSurface:
    points: numpy.ndarray
    triangles: numpy.ndarray
    # From the engine's space back to the object's own. The axes of both run the same way.
    to_local: Matrix

    def in_engine(self, place: Sequence[float]) -> Vector:
        return self.to_local.inverted() @ Vector(place)


def read_surface(obj: bpy.types.Object, depsgraph: bpy.types.Depsgraph) -> SourceSurface:
    if not obj.matrix_world.determinant():
        raise ValueError(f"{obj.name} has a scale of zero.")
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        if not mesh.polygons:
            raise ValueError(f"{obj.name} has no faces.")
        points, triangles = vertex_positions(mesh), triangle_corners(mesh)
    finally:
        evaluated.to_mesh_clear()
    # Turned back to the object's own axes, where its mirrors are.
    turn = obj.matrix_world.to_quaternion().to_matrix().to_4x4()
    upright = turn.inverted() @ obj.matrix_world
    placed = numpy.array(upright)
    points = points.astype(numpy.float64) @ placed[:3, :3].T + placed[:3, 3]
    low, high = points.min(axis=0), points.max(axis=0)
    centre, size = (low + high) / 2, float((high - low).max())
    if not size:
        raise ValueError(f"{obj.name} has no size, all its points are in one place.")
    to_upright = Matrix.Translation(Vector(centre)) @ Matrix.Scale(size, 4)
    return SourceSurface((points - centre) / size, triangles, upright.inverted() @ to_upright)


def needs_measuring(obj: bpy.types.Object) -> bool:
    settings = obj.wf_create_retopology
    if settings.measured_faces != len(obj.data.polygons):
        return True
    return bool(settings.measured_faces) and tuple(settings.measured_places) != few_places(obj.data)


def few_places(mesh: bpy.types.Mesh) -> tuple[float, ...]:
    # Enough to notice that a mesh changed, and quick enough for every redraw.
    vertices = mesh.vertices
    return tuple(value for share in range(3) for value in vertices[share * len(vertices) // 3].co)


def measure_sides(obj: bpy.types.Object, surface: SourceSurface) -> None:
    # The axes on which the mesh mirrors itself turn on. After that they are the user's, until the
    # mesh changes so much that an axis no longer mirrors, or starts to.
    settings = obj.wf_create_retopology
    found = matches(surface.points, surface.triangles, surface.in_engine((0, 0, 0)))
    for axis, match in enumerate(found):
        place = Vector((0, 0, 0))
        place[axis] = match.place
        settings.mirror_at[axis] = (surface.to_local @ place)[axis]
        alone = mirrors_itself(match.share)
        if not settings.measured_faces or alone != mirrors_itself(settings.alike[axis]):
            settings.mirror[axis] = alone
            settings.mirror_below[axis] = BELOW_AT_FIRST[axis]
        settings.alike[axis] = match.share
    settings.measured_faces = len(obj.data.polygons)
    settings.measured_places = few_places(obj.data)


def mirror_planes(obj: bpy.types.Object, surface: SourceSurface) -> tuple[Plane, ...]:
    settings = obj.wf_create_retopology
    middle = surface.in_engine(settings.mirror_at)
    planes = []
    for axis in range(len(AXES)):
        if settings.mirror[axis]:
            # A negative scale turns the axis around.
            above = (surface.to_local[axis][axis] > 0) != settings.mirror_below[axis]
            planes.append(Plane(axis, middle[axis], 1 if above else -1))
    return tuple(planes)


def place_quads(
    source: bpy.types.Object,
    points: numpy.ndarray,
    quads: numpy.ndarray,
    to_local: Matrix,
    scene: bpy.types.Scene,
) -> bpy.types.Object:
    _discard_result(source)
    name = f"{source.name} Retopology"
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points, [], quads, shade_flat=False)
    mesh.transform(to_local)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    obj.matrix_world = source.matrix_world
    obj[contract.STAGE_KEY] = contract.RETOPOLOGY_STAGE
    obj.wf_create_retopology.source = source
    source.wf_create_retopology.result = obj
    ensure_collection(scene, contract.RETOPOLOGY_COLLECTION_NAME).objects.link(obj)
    return obj


def _discard_result(source: bpy.types.Object) -> None:
    # A copy of the original carries the same result: only the original's own is replaced.
    result = source.wf_create_retopology.result
    if result is None or result.wf_create_retopology.source != source:
        return
    mesh = result.data
    bpy.data.objects.remove(result)
    if not mesh.users:
        bpy.data.meshes.remove(mesh)
