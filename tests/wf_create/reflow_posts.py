# A round post on a square block, with a peg on its side where it is asked for: a body that turns
# round an axis, and what does not. The rows round it may lean.
import numpy
from reflow_wires import quad_ball

from wf_create.reflow.quad_mesh import QuadMesh
from wf_create.reflow.tubes.blocks import block_over
from wf_create.reflow.tubes.profiles import Part
from wf_create.reflow.tubes.ring_net import RingNet
from wf_create.services.polylines import Line
from wf_create.services.surface_fit import folded_vertices
from wf_create.services.surface_topology import halves

COLUMNS = 32
QUAD = 2 * numpy.pi / COLUMNS
TOP = 7.0
# The block, half as wide and as high as this; the post has a radius of one.
_WIDE, _HIGH = 2.2, 1.0
# How far the rings are from the axis, how high, and how round: from the bottom of the block up.
_OUTLINE = numpy.array(
    [(_WIDE, 0, 0), (_WIDE, _HIGH, 0), (1, _HIGH, 1), (1, TOP, 1), (0.6, TOP, 1)]
)
_ROWS = (5, 6, 30, 2)
_POST = sum(_ROWS[:2])
# The peg: its first row on the post, how many quads it is wide and high, how many it is long.
_PEG_ROW, _PEG_SIDE, _PEG_LONG = 5, 5, 6
# The rows of the post that lean.
_LEANING = 14, 29


def post(fine: int = 1, *, peg: bool = False, lean: float = 0.0) -> QuadMesh:
    # fine: how many quads there are for one of the usual size, each way. lean: how much higher
    # the highest place of a row is than its middle.
    columns = COLUMNS * fine
    ends = numpy.cumsum([0, *_ROWS]) * fine
    rows = numpy.arange(ends[-1] + 1)
    away, height, rounded = (numpy.interp(rows, ends, values)[:, None] for values in _OUTLINE.T)
    turns = numpy.arange(columns) * 2 * numpy.pi / columns
    circle = numpy.stack((numpy.cos(turns), numpy.sin(turns)), axis=1)
    square = circle / numpy.abs(circle).max(axis=1)[:, None]
    flat = away[..., None] * (rounded[..., None] * circle + (1 - rounded[..., None]) * square)
    start, end = ((_POST + row) * fine for row in _LEANING)
    leaning = numpy.sin(numpy.clip((rows - start) / (end - start), 0, 1) * numpy.pi) ** 2
    height = height + lean * leaning[:, None] * numpy.sin(turns)
    points = numpy.concatenate((flat, height[..., None]), axis=2).reshape(-1, 3)
    numbers = numpy.arange(len(points)).reshape(-1, columns)
    beside = numpy.roll(numbers, -1, axis=1)
    quads = numpy.stack((numbers[:-1], beside[:-1], beside[1:], numbers[1:]), axis=2)
    points, bottom = _closed(points, numbers[0])
    points, top = _closed(points, numbers[-1])
    if not peg:
        quads = quads.reshape(-1, 4)
        return QuadMesh(points, numpy.concatenate((quads, bottom[:, ::-1], top)))
    first, side = (_POST + _PEG_ROW) * fine, _PEG_SIDE * fine
    patch = numbers[first : first + side + 1, : side + 1]
    kept = numpy.ones(quads.shape[:2], dtype=bool)
    kept[first : first + side, :side] = False
    points, sides = _pegged(points, patch, _PEG_LONG * fine)
    return QuadMesh(points, numpy.concatenate((quads[kept], bottom[:, ::-1], top, sides)))


def _closed(points: numpy.ndarray, ring: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The same height all over the inside. The corners of the block lie in those of the square.
    rows = len(ring) // 4
    columns = len(ring) // 2 - rows
    ring = numpy.roll(ring, -columns // 2)
    quads, _ = block_over(ring.tolist(), len(points))
    down, along = (numpy.linspace(0, 1, count + 1)[1:-1] for count in (rows, columns))
    first, second, third = points[ring[[0, columns, columns + rows]]]
    inside = (
        first + along[None, :, None] * (second - first) + down[:, None, None] * (third - second)
    )
    return numpy.concatenate((points, inside.reshape(-1, 3))), quads


def _pegged(
    points: numpy.ndarray, patch: numpy.ndarray, long: int
) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The patch pulled out of the post, along the way its middle looks.
    size = patch.shape[0]
    rim = numpy.concatenate((patch[0, :-1], patch[:-1, -1], patch[-1, :0:-1], patch[:0:-1, 0]))
    middle = points[patch].reshape(-1, 3).mean(axis=0) * (1, 1, 0)
    out = middle / numpy.linalg.norm(middle)
    end = 1 + _PEG_LONG * QUAD
    moved = points[patch] + (end - points[patch] @ out)[..., None] * out
    lifted = patch.copy()
    lifted[:] = len(points) + numpy.arange(size * size).reshape(size, size)
    base, tip = points[rim], points[rim] + (end - points[rim] @ out)[:, None] * out
    share = numpy.arange(1, long)[:, None, None] / long
    between = len(points) + moved[..., 0].size
    rings = [rim]
    rings += list(between + numpy.arange((long - 1) * len(rim)).reshape(long - 1, -1))
    rows = numpy.concatenate((lifted[0, :-1], lifted[:-1, -1], lifted[-1, :0:-1], lifted[:0:-1, 0]))
    rings = numpy.array([*rings, rows])
    beside = numpy.roll(rings, -1, axis=1)
    sides = numpy.stack((rings[:-1], beside[:-1], beside[1:], rings[1:]), axis=2)
    face = numpy.stack((lifted[:-1, :-1], lifted[:-1, 1:], lifted[1:, 1:], lifted[1:, :-1]), axis=2)
    points = numpy.concatenate(
        (points, moved.reshape(-1, 3), (base + share * (tip - base)).reshape(-1, 3))
    )
    return points, numpy.concatenate((sides.reshape(-1, 4), face.reshape(-1, 4)))


def tube_of_net(net: RingNet, heights: numpy.ndarray, radii: float | numpy.ndarray) -> QuadMesh:
    # The rings of the net round one line, closed by a block at both ends. heights, radii: by ring.
    rings = numpy.arange(len(heights))
    away, height = (
        numpy.interp(net.rings, rings, numpy.broadcast_to(values, rings.shape))
        for values in (radii, heights)
    )
    turns = net.turns * 2 * numpy.pi
    points = numpy.stack((away * numpy.cos(turns), away * numpy.sin(turns), height), axis=1)
    # With the corners of the blocks out of line no column comes back to where it started.
    points, bottom = _closed(points, numpy.roll(numpy.flatnonzero(net.rings == 0), 1))
    points, top = _closed(points, numpy.array(net.last))
    return QuadMesh(points, numpy.concatenate((net.quads, bottom[:, ::-1], top)))


def slab() -> QuadMesh:
    # A block with three different sides: nothing in it turns.
    ball = quad_ball()
    out = ball.points / numpy.abs(ball.points).max(axis=1)[:, None]
    return QuadMesh(out * (1.0, 1.2, 0.8), ball.quads)


def is_closed(mesh: QuadMesh) -> bool:
    # With the same side out all over.
    sides = numpy.stack((mesh.quads, numpy.roll(mesh.quads, -1, axis=1)), axis=2).reshape(-1, 2)
    there = {tuple(side) for side in sides.tolist()}
    return len(there) == len(sides) and all((end, start) in there for start, end in there)


def is_sound(mesh: QuadMesh) -> bool:
    return is_closed(mesh) and not folded_vertices(mesh.points, mesh.quads).any()


def part_of(mesh: QuadMesh, *lines: Line) -> Part:
    size = float(numpy.ptp(mesh.points, axis=0).max())
    return Part(mesh.points, halves(mesh.quads), QUAD, size, lines)


def level_line(height: float) -> Line:
    # Once round the post.
    turns = numpy.linspace(0, 2 * numpy.pi, 129)
    points = numpy.stack((numpy.cos(turns), numpy.sin(turns), 0 * turns + height), axis=1)
    return Line(points, closed=True)
