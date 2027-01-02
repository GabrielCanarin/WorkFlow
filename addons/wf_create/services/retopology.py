# Reads the mesh to rebuild and puts the finished quads in its place. The engine sees the mesh as
# it stands in the scene, modifiers and scale included, centred and one unit large.
from dataclasses import dataclass

import bpy
import numpy
from mathutils import Matrix, Vector

from ..core import contract
from ..core.mirror import AXES, BELOW_AT_FIRST, Plane, mirrors_itself
from .heat_paint import read_paint, write_paint
from .importer import ensure_collection
from .mesh_data import triangle_corners, vertex_normals, vertex_positions
from .symmetry import matches


@dataclass(frozen=True)
class SourceSurface:
    points: numpy.ndarray
    triangles: numpy.ndarray
    # From the engine's space back to the object's own. The axes of both run the same way.
    to_local: Matrix
    # Which way each point faces and what was painted on it, when something was.
    facing: numpy.ndarray | None = None
    paint: numpy.ndarray | None = None


@dataclass(frozen=True)
class _Made:
    points: numpy.ndarray
    quads: numpy.ndarray
    paint: numpy.ndarray | None


def read_surface(obj: bpy.types.Object, depsgraph: bpy.types.Depsgraph) -> SourceSurface:
    if not obj.matrix_world.determinant():
        raise ValueError(f"{obj.name} has a scale of zero.")
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        if not mesh.polygons:
            raise ValueError(f"{obj.name} has no faces.")
        points, triangles = vertex_positions(mesh), triangle_corners(mesh)
        paint = read_paint(mesh)
        normals = None if paint is None else vertex_normals(mesh)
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
    to_local = upright.inverted() @ to_upright
    facing = None if normals is None else facing_in_engine(normals, to_local)
    return SourceSurface((points - centre) / size, triangles, to_local, facing, paint)


def in_the_engine(mesh: bpy.types.Mesh, to_local: Matrix) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The vertices in the space of the engine and the way they face there.
    to_engine = numpy.array(to_local.inverted())
    places = vertex_positions(mesh) @ to_engine[:3, :3].T + to_engine[:3, 3]
    return places, facing_in_engine(vertex_normals(mesh), to_local)


def facing_in_engine(normals: numpy.ndarray, to_local: Matrix) -> numpy.ndarray:
    turned = numpy.array(to_local)[:3, :3]
    # A mirrored object turns its faces inside out.
    facing = normals @ turned * numpy.sign(numpy.linalg.det(turned))
    return facing / (numpy.linalg.norm(facing, axis=-1, keepdims=True) + 1e-20)


def needs_measuring(obj: bpy.types.Object) -> bool:
    settings = obj.wf_create_retopology
    if settings.measured_faces != len(obj.data.polygons):
        return True
    return bool(settings.measured_faces) and tuple(settings.measured_places) != few_places(obj.data)


def few_places(mesh: bpy.types.Mesh) -> tuple[float, ...]:
    if not mesh.vertices:
        return ()
    # Enough to notice that a mesh changed, and quick enough for every redraw.
    vertices = mesh.vertices
    return tuple(value for share in range(3) for value in vertices[share * len(vertices) // 3].co)


def measure_sides(obj: bpy.types.Object, surface: SourceSurface) -> None:
    # The axes on which the mesh mirrors itself turn on. After that they are the user's, until the
    # mesh changes so much that an axis no longer mirrors, or starts to.
    settings = obj.wf_create_retopology
    found = matches(surface.points, surface.triangles, surface.to_local.inverted().translation)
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


def follow_choices(obj: bpy.types.Object, choices: bpy.types.PropertyGroup) -> None:
    # What a card asks for goes to the mesh, once measured, so the panel shows it and goes on from
    # there.
    settings = obj.wf_create_retopology
    for name in ("auto_quads", "quads", "detail", "smooth", "hard_edges"):
        setattr(settings, name, getattr(choices, name))
    settings.mirror = [choices.auto_mirror and mirrors_itself(share) for share in settings.alike]


def mirror_planes(obj: bpy.types.Object, to_local: Matrix) -> tuple[Plane, ...]:
    settings = obj.wf_create_retopology
    middle = to_local.inverted() @ Vector(settings.mirror_at)
    planes = []
    for axis in range(len(AXES)):
        if settings.mirror[axis]:
            # A negative scale turns the axis around.
            above = (to_local[axis][axis] > 0) != settings.mirror_below[axis]
            planes.append(Plane(axis, middle[axis], 1 if above else -1))
    return tuple(planes)


def place_quads(  # noqa: PLR0913 - the new mesh and where it goes
    source: bpy.types.Object,
    points: numpy.ndarray,
    quads: numpy.ndarray,
    to_local: Matrix,
    scene: bpy.types.Scene,
    *,
    paint: numpy.ndarray | None = None,
) -> bpy.types.Object:
    _discard_results(source)
    made = _Made(points, quads, paint)
    obj = _placed(source, f"{source.name} Retopology", made, to_local, scene)
    source.wf_create_retopology.result = obj
    return obj


def place_parts(  # noqa: PLR0913 - the new meshes and where they go
    source: bpy.types.Object,
    points: numpy.ndarray,
    quads: numpy.ndarray,
    to_local: Matrix,
    scene: bpy.types.Scene,
    *,
    part: numpy.ndarray,
    paint: numpy.ndarray | None = None,
) -> list[bpy.types.Object]:
    # part: by quad the number of the mesh it goes to.
    _discard_results(source)
    settings, made = source.wf_create_retopology, []
    for number in range(int(part.max()) + 1):
        used, own = numpy.unique(quads[part == number], return_inverse=True)
        each = _Made(points[used], own.reshape(-1, 4), None if paint is None else paint[used])
        obj = _placed(source, f"{source.name} Part {number + 1}", each, to_local, scene)
        settings.parts.add().mesh = obj
        made.append(obj)
    settings.result = made[0]
    return made


def _placed(
    source: bpy.types.Object, name: str, made: _Made, to_local: Matrix, scene: bpy.types.Scene
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(made.points, [], made.quads, shade_flat=False)
    mesh.transform(to_local)
    mesh.update()
    if made.paint is not None:
        write_paint(mesh, made.paint)
    obj = bpy.data.objects.new(name, mesh)
    obj.matrix_world = source.matrix_world
    obj[contract.STAGE_KEY] = contract.RETOPOLOGY_STAGE
    obj.wf_create_retopology.source = source
    ensure_collection(scene, contract.RETOPOLOGY_COLLECTION_NAME).objects.link(obj)
    return obj


def own_results(source: bpy.types.Object) -> list[bpy.types.Object]:
    # One for each part of a mesh that was cut. A copy of the original carries the same results,
    # which are not its own.
    settings = source.wf_create_retopology
    made = [part.mesh for part in settings.parts] or [settings.result]
    return [each for each in made if each and each.wf_create_retopology.source == source]


def _discard_results(source: bpy.types.Object) -> None:
    for result in own_results(source):
        mesh = result.data
        bpy.data.objects.remove(result)
        if not mesh.users:
            bpy.data.meshes.remove(mesh)
    source.wf_create_retopology.parts.clear()
