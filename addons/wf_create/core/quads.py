# The numbers the retopology engine asks for, and the meshes that go in and come out of it.
import math
from dataclasses import dataclass

Vector3 = tuple[float, float, float]

# The engine works on its own copy of the surface. Four triangles per quad keep the detail a quad
# can show; the limits keep small targets faithful and large ones affordable.
_TRIANGLES_PER_QUAD = 4
_MIN_SURFACE = 20_000
_MAX_SURFACE = 160_000
# The engine makes quads alike and sees no detail smaller than one, so a mesh starts with twice the
# quads asked for, within these limits, and loses the ones its shape does not need.
_DENSE, _DENSEST = 24_000, 40_000
# As many show the shape well enough to clean it and to count what it needs.
_BROAD = 12_000
# What a mesh needs when nobody says how many, for each unit its surface bends beside its size: a
# helmet comes to about 2,300 and a lantern to 5,600.
_PER_BEND, _FEWEST, _MOST = 150, 1_000, 6_000

# Of the quads the engine makes beside a drawn line, how many stay.
_KEPT = 0.25
# The fewest triangles that still show the shape between two quads.
_PLAIN = 80_000


@dataclass(frozen=True)
class TriangleMesh:
    vertices: tuple[Vector3, ...]
    triangles: tuple[tuple[int, int, int], ...]

    def __post_init__(self) -> None:
        if not self.triangles:
            raise ValueError(f"The mesh has no triangles, only {len(self.vertices)} vertices.")


# One side of an edge the engine must keep: 1 when convex, the triangle, its corner.
Side = tuple[int, int, int]


@dataclass(frozen=True)
class Layout:
    mesh: TriangleMesh
    sharp: tuple[Side, ...]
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


def dense_quads(target_quads: int | None) -> int:
    # None leaves the number to the shape, which never needs more than the least there are.
    if target_quads is None:
        return _DENSE
    _require_quads(target_quads)
    return max(target_quads, _DENSE, min(2 * target_quads, _DENSEST))


def broad_quads(dense_quads: int) -> int:
    # Tears are wider than the least of the dense quads, and what only those show does not ask for
    # more of them. All that the most of them show made the rows of an armor ragged.
    return max(dense_quads - _BROAD, min(dense_quads, _BROAD))


def needed_quads(bend: float, area: float, parts: int = 1) -> int:
    # For one of `parts` alike. `bend` is how much its surface turns, summed over its area.
    if area <= 0:
        raise ValueError(f"The mesh has no area, got {area}.")
    whole = _PER_BEND * bend * parts / math.sqrt(area * parts)
    return round(min(max(whole, _FEWEST), _MOST) / parts)


def kept_quads(share: float, dense_quads: int, needed: int) -> int:
    # Where the user drew lines, over this share of the surface, more of the dense quads stay.
    return max(needed, round(needed * (1 - share) + _KEPT * dense_quads * share))


def quad_size(area: float, target_quads: int) -> float:
    _require_quads(target_quads)
    return math.sqrt(area / target_quads)


def plain_triangles(target_quads: int) -> int:
    # For the shape without its small relief: fewer triangles make every later step faster.
    return max(_PLAIN, min(target_quads * 20 // 3, input_triangles(target_quads)))


def input_triangles(target_quads: int) -> int:
    # The engine rebuilds the surface anyway: denser input only makes it slower.
    return surface_faces(target_quads) * 5 // 3


def border_sides(mesh: TriangleMesh) -> tuple[Side, ...]:
    # Unless it is told to keep them, the engine wears the open borders of a surface away.
    sides = {}
    for face, corners in enumerate(mesh.triangles):
        for corner in range(3):
            ends = frozenset((corners[corner], corners[(corner + 1) % 3]))
            sides[ends] = None if ends in sides else (1, face, corner)
    return tuple(side for side in sides.values() if side is not None)


def border_length(mesh: TriangleMesh) -> float:
    return sum(
        math.dist(
            mesh.vertices[mesh.triangles[face][corner]],
            mesh.vertices[mesh.triangles[face][(corner + 1) % 3]],
        )
        for _, face, corner in border_sides(mesh)
    )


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
