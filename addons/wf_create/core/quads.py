# The numbers the retopology engine asks for, and the meshes that go in and come out of it.
import math
from dataclasses import dataclass

Vector3 = tuple[float, float, float]

# The engine works on its own copy of the surface. Six triangles per quad keep the detail a quad
# can show; the limits keep small targets faithful and large ones affordable.
_TRIANGLES_PER_QUAD = 6
_MIN_SURFACE = 20_000
_MAX_SURFACE = 160_000


@dataclass(frozen=True)
class TriangleMesh:
    vertices: tuple[Vector3, ...]
    triangles: tuple[tuple[int, int, int], ...]

    def __post_init__(self) -> None:
        if not self.triangles:
            raise ValueError(f"The mesh has no triangles, only {len(self.vertices)} vertices.")


@dataclass(frozen=True)
class Layout:
    mesh: TriangleMesh
    # One side of an edge the quads must follow: 1 when convex, the triangle, its corner.
    sharp: tuple[tuple[int, int, int], ...]
    # The way the quads run on each triangle.
    directions: tuple[Vector3, ...]


@dataclass(frozen=True)
class QuadMesh:
    vertices: tuple[Vector3, ...]
    faces: tuple[tuple[int, ...], ...]


def _require_quads(target_quads: int) -> None:
    if target_quads <= 0:
        raise ValueError(f"The number of quads must be positive, got {target_quads}.")


def surface_faces(target_quads: int) -> int:
    _require_quads(target_quads)
    return min(max(target_quads * _TRIANGLES_PER_QUAD, _MIN_SURFACE), _MAX_SURFACE)


def quad_size(area: float, target_quads: int) -> float:
    _require_quads(target_quads)
    return math.sqrt(area / target_quads)


def input_triangles(target_quads: int) -> int:
    # The engine rebuilds the surface anyway: denser input only makes it slower.
    return surface_faces(target_quads) * 5 // 3


def edge_scale(mesh: TriangleMesh, target_quads: int) -> float:
    _require_quads(target_quads)
    # The engine measures quads in average edges of the mesh it receives, along each triangle.
    area = length = 0.0
    for triangle in mesh.triangles:
        a, b, c = (mesh.vertices[index] for index in triangle)
        sides = (math.dist(a, b), math.dist(b, c), math.dist(c, a))
        half = sum(sides) / 2
        area += math.sqrt(max(half * math.prod(half - side for side in sides), 0.0))
        length += sum(sides)
    if area <= 0:
        raise ValueError(f"The mesh has no area, got {area}.")
    return quad_size(area, target_quads) / (length / (3 * len(mesh.triangles)))


def setup_text(template: str, scale: float) -> str:
    return template.replace("{scale}", f"{scale:.6f}")
