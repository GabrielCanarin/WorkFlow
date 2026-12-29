# Traces every loose piece of a surface by itself and fills it with quads, side by side.
import os
import shutil
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy

from ..core.quads import QuadMesh, Side
from .files import Cancelled
from .programs import ProgramError, run_program

_NAME = "layout_rem_p0"
# A program that takes longer has lost its way. The largest shapes take a tenth of this.
LONGEST_SECONDS = 240.0
# What even the smallest piece is asked for.
_LEAST_QUADS = 6
_LEAST_FACES = 60
# As a cosine: how much an edge turns that a rebuilt piece keeps.
_CREASE = 0.7
# The share of its surface that a piece may lose when it is rebuilt.
_WORN = 0.03
# Which pieces the engine could not do, and why. The others go on without them.
LEFT_OUT = "left_out.txt"
# What a program that lost its way gives, or leaves behind. Any other error, such as a full disk,
# would lose every piece that comes after: it stops the work.
_FAILURES = (ProgramError, FileNotFoundError, ValueError)

# Points and triangles.
Mesh = tuple[numpy.ndarray, numpy.ndarray]
Rebuild = Callable[[Path, numpy.ndarray, numpy.ndarray, int], Mesh]


@dataclass(frozen=True)
class Traced:
    points: numpy.ndarray
    triangles: numpy.ndarray
    # Of each triangle.
    patches: numpy.ndarray
    corners: list[list[int]]
    # A triangle and one of its sides; a vertex.
    sharp: numpy.ndarray
    sharp_corners: numpy.ndarray


def pieces_of(triangles: numpy.ndarray, count: int) -> numpy.ndarray:
    # The piece of each triangle.
    first = numpy.arange(count)
    while True:
        least = first.copy()
        lowest = first[triangles].min(1)
        for corner in triangles.T:
            numpy.minimum.at(least, corner, lowest)
        least = least[least]
        if (least == first).all():
            return numpy.unique(first[triangles[:, 0]], return_inverse=True)[1]
        first = least


def crease_sides(points: numpy.ndarray, triangles: numpy.ndarray) -> list[Side]:
    a, b, c = (points[corner] for corner in triangles.T)
    facing = numpy.cross(b - a, c - a)
    facing /= numpy.maximum(numpy.linalg.norm(facing, axis=1), 1e-30)[:, None]
    sides = numpy.stack((triangles, numpy.roll(triangles, -1, 1)), 2).reshape(-1, 2)
    keys = numpy.sort(sides, 1) @ [len(points), 1]
    order = numpy.argsort(keys, kind="stable")
    same = keys[order[1:]] == keys[order[:-1]]
    one, other = order[:-1][same], order[1:][same]
    turned = (facing[one // 3] * facing[other // 3]).sum(1) < _CREASE
    return [(1, side // 3, side % 3) for side in one[turned].tolist()]


def covers(made: Mesh, given: Mesh) -> bool:
    return _areas(*made).sum() > (1 - _WORN) * _areas(*given).sum()


def rebuild_pieces(
    points: numpy.ndarray, triangles: numpy.ndarray, faces: int, rebuild: Rebuild, folder: Path
) -> Mesh:
    # The same surface with so many even triangles, each piece in a folder of its own.
    pieces = pieces_of(triangles, len(points))
    areas = numpy.bincount(pieces, _areas(points, triangles))

    def rebuilt(piece: int) -> Mesh:
        at = folder / str(piece)
        at.mkdir(parents=True)
        held = numpy.flatnonzero(pieces == piece)
        own, corners = numpy.unique(triangles[held], return_inverse=True)
        share = max(round(faces * areas[piece] / areas.sum()), _LEAST_FACES)
        try:
            return rebuild(at, points[own], corners.reshape(-1, 3), share)
        except _FAILURES as error:
            # As it was it still follows the shape.
            _leave_out(folder.parent, "not rebuilt", len(held), error)
            return points[own], corners.reshape(-1, 3)

    shutil.rmtree(folder, ignore_errors=True)
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        made = list(pool.map(rebuilt, numpy.argsort(-areas).tolist()))
    shutil.rmtree(folder, ignore_errors=True)
    starts = numpy.cumsum([0, *(len(each) for each, _ in made)]).tolist()
    moved = [each + start for (_, each), start in zip(made, starts, strict=False)]
    return numpy.concatenate([each for each, _ in made]), numpy.concatenate(moved)


def trace_pieces(
    program: Path, work: Path, pieces: numpy.ndarray, settings: str, cancelled: Cancelled
) -> None:
    # `work` holds the files of the whole layout, and gets those the engine would leave there.
    points, triangles = _read_obj(work / "layout.obj")
    sharp = numpy.loadtxt(work / "layout.sharp", int, delimiter=",", skiprows=1, ndmin=2)
    sharp = sharp.reshape(-1, 3)
    ways = numpy.loadtxt(work / "layout.rosy", skiprows=2, ndmin=2)
    folder = work / "pieces"
    shutil.rmtree(folder, ignore_errors=True)

    def traced(piece: int) -> Traced | None:
        faces = numpy.flatnonzero(pieces == piece)
        own, corners = numpy.unique(triangles[faces], return_inverse=True)
        corners = corners.reshape(-1, 3)
        place = numpy.full(len(triangles), -1)
        place[faces] = numpy.arange(len(faces))
        held = sharp[place[sharp[:, 1]] >= 0]
        held = numpy.column_stack((held[:, 0], place[held[:, 1]], held[:, 2]))
        at = folder / str(piece)
        at.mkdir(parents=True)
        _write_obj(at / "layout.obj", points[own], corners)
        _write_rows(at / "layout.sharp", f"{len(held)}\n", "%d,%d,%d\n", held)
        _write_rows(at / "layout.rosy", f"{len(faces)}\n4\n", "%.6f %.6f %.6f\n", ways[faces])
        (at / "keep.txt").write_text(settings, encoding="ascii")
        command = [program, "layout.obj", "2", "keep.txt", "layout.sharp", "layout.rosy"]
        try:
            run_program(command, at, cancelled, longest=LONGEST_SECONDS)
            return read_traced(at)
        except _FAILURES as error:
            _leave_out(work, "not traced", len(faces), error)
            return None

    largest_first = numpy.argsort(-numpy.bincount(pieces), kind="stable").tolist()
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        found = [each for each in pool.map(traced, largest_first) if each is not None]
    shutil.rmtree(folder, ignore_errors=True)
    if not found:
        raise ProgramError("The engine could not trace the flow.")
    write_traced(work, _joined(found))


def place_pieces(
    traced: Traced, target_quads: int, fill: Callable[[Path, Traced, int], QuadMesh], folder: Path
) -> QuadMesh:
    # `fill` gives a piece so many quads in a folder of its own. Each piece takes its share of them.
    pieces = pieces_of(traced.triangles, len(traced.points))
    areas = numpy.bincount(pieces, _areas(traced.points, traced.triangles))
    asked = numpy.maximum(numpy.round(target_quads * areas / areas.sum()), _LEAST_QUADS)

    def filled(piece: int) -> QuadMesh | None:
        at = folder / str(piece)
        at.mkdir(parents=True)
        try:
            return fill(at, _piece(traced, pieces == piece), int(asked[piece]))
        except _FAILURES as error:
            _leave_out(folder.parent, "not filled", int((pieces == piece).sum()), error)
            return None

    shutil.rmtree(folder, ignore_errors=True)
    with ThreadPoolExecutor(max(2, (os.cpu_count() or 1) // 2)) as pool:
        made = [each for each in pool.map(filled, numpy.argsort(-areas).tolist()) if each]
    shutil.rmtree(folder, ignore_errors=True)
    vertices, faces = [], []
    for each in made:
        faces += [tuple(index + len(vertices) for index in face) for face in each.faces]
        vertices += each.vertices
    if not faces:
        raise ProgramError("The engine could not place the quads.")
    return QuadMesh(tuple(vertices), tuple(faces))


def _leave_out(work: Path, what: str, triangles: int, error: Exception) -> None:
    with (work / LEFT_OUT).open("a", encoding="utf-8") as stream:
        stream.write(f"{what}, {triangles} triangles: {error}\n")


def _piece(traced: Traced, held: numpy.ndarray) -> Traced:
    faces = numpy.flatnonzero(held)
    own, triangles = numpy.unique(traced.triangles[faces], return_inverse=True)
    names, patches = numpy.unique(traced.patches[faces], return_inverse=True)
    at, place = numpy.full(len(traced.points), -1), numpy.full(len(held), -1)
    at[own], place[faces] = numpy.arange(len(own)), numpy.arange(len(faces))
    sharp = numpy.column_stack((place[traced.sharp[:, 0]], traced.sharp[:, 1]))
    ends = at[traced.sharp_corners]
    corners = [at[traced.corners[name]].tolist() for name in names.tolist()]
    return Traced(
        traced.points[own],
        triangles.reshape(-1, 3),
        patches,
        corners,
        sharp[sharp[:, 0] >= 0],
        ends[ends >= 0],
    )


def _areas(points: numpy.ndarray, triangles: numpy.ndarray) -> numpy.ndarray:
    a, b, c = (points[corner] for corner in triangles.T)
    return numpy.linalg.norm(numpy.cross(b - a, c - a), axis=1) / 2


def _joined(found: list[Traced]) -> Traced:
    points = numpy.cumsum([0, *(len(each.points) for each in found)]).tolist()
    faces = numpy.cumsum([0, *(len(each.triangles) for each in found)]).tolist()
    patches = numpy.cumsum([0, *(len(each.corners) for each in found)]).tolist()

    def together(moved: Callable[[Traced, int], numpy.ndarray]) -> numpy.ndarray:
        return numpy.concatenate([moved(each, place) for place, each in enumerate(found)])

    return Traced(
        together(lambda each, _: each.points),
        together(lambda each, place: each.triangles + points[place]),
        together(lambda each, place: each.patches + patches[place]),
        [
            [corner + points[place] for corner in corners]
            for place, each in enumerate(found)
            for corners in each.corners
        ],
        together(lambda each, place: numpy.add(each.sharp, (faces[place], 0))),
        together(lambda each, place: each.sharp_corners + points[place]),
    )


def read_traced(folder: Path) -> Traced:
    points, triangles = _read_obj(folder / f"{_NAME}.obj")
    patches = numpy.loadtxt(folder / f"{_NAME}.patch", int, skiprows=1, ndmin=1)
    count, *numbers = map(int, (folder / f"{_NAME}.corners").read_text(encoding="ascii").split())
    corners, start = [], 0
    for _ in range(count):
        end = start + 1 + numbers[start]
        corners.append(numbers[start + 1 : end])
        start = end
    text = (folder / f"{_NAME}.feature").read_text(encoding="ascii").split("\n", 1)[1]
    sharp = numpy.array(text.replace(",", " ").split(), int).reshape(-1, 2)
    ends = (folder / f"{_NAME}.c_feature").read_text(encoding="ascii").split()[1:]
    if not len(triangles) or not corners:
        raise ValueError("The engine left nothing of the piece.")
    return Traced(points, triangles, patches, corners, sharp, numpy.array(ends, int))


def write_traced(folder: Path, traced: Traced) -> None:
    _write_obj(folder / f"{_NAME}.obj", traced.points, traced.triangles)
    rows = (
        ("patch", "%d\n", traced.patches[:, None]),
        ("feature", "%d,%d\n", traced.sharp),
        ("c_feature", "%d\n", traced.sharp_corners[:, None]),
    )
    for name, form, values in rows:
        _write_rows(folder / f"{_NAME}.{name}", f"{len(values)}\n", form, values)
    lines = [str(len(traced.corners))]
    lines += [" ".join(map(str, (len(each), *each))) for each in traced.corners]
    (folder / f"{_NAME}.corners").write_text("\n".join(lines) + "\n", encoding="ascii")


def _read_obj(path: Path) -> tuple[numpy.ndarray, numpy.ndarray]:
    points, faces = [], []
    for line in path.read_text(encoding="ascii", errors="replace").splitlines():
        kind, *values = line.split() or [""]
        if kind == "v":
            points.append(values[:3])
        elif kind == "f":
            faces.append([value.split("/")[0] for value in values])
    triangles = numpy.array(faces, int).reshape(-1, 3) - 1
    return numpy.array(points, float).reshape(-1, 3), triangles


def _write_obj(path: Path, points: numpy.ndarray, triangles: numpy.ndarray) -> None:
    with path.open("w", encoding="ascii", newline="\n") as stream:
        stream.writelines(f"v {x:.9g} {y:.9g} {z:.9g}\n" for x, y, z in points.tolist())
        stream.writelines(f"f {a} {b} {c}\n" for a, b, c in (triangles + 1).tolist())


def _write_rows(path: Path, head: str, form: str, rows: numpy.ndarray) -> None:
    with path.open("w", encoding="ascii", newline="\n") as stream:
        stream.write(head)
        stream.writelines(form % tuple(row) for row in rows.tolist())
