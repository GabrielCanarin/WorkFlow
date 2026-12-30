# Runs the bundled retopology programs (ADR 0009): triangles in, quads out, through files in a
# folder of their own. Three steps: rebuild the surface, trace the layout, fill it with quads.
import contextlib
import shutil
import stat
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy

from ..core.patches import with_enough_corners
from ..core.quads import (
    Layout,
    QuadMesh,
    Side,
    TriangleMesh,
    border_sides,
    edge_scale,
    setup_text,
)
from .files import Cancelled
from .programs import ProgramError, run_program
from .trace_pieces import (
    LONGEST_SECONDS,
    Mesh,
    Traced,
    covers,
    crease_sides,
    pieces_of,
    place_pieces,
    read_traced,
    rebuild_pieces,
    trace_pieces,
    write_traced,
)

PROGRAMS = ("quadwild", "quad_from_patches")

_COMMON = "sharp_feature_thr 35\nalpha 0.01\nscaleFact 1\n"
_REBUILD = f"do_remesh 1\n{_COMMON}compute_field 0\n"
_KEEP = f"do_remesh 0\n{_COMMON}"
_SETTINGS = ("flow.json", "matching.json")
_PATCHES = "layout_rem_p0.obj"
_PATCH_OF_EACH = "layout_rem_p0.patch"
_CORNERS_OF_EACH = "layout_rem_p0.corners"
_TRACED = "layout_rem_p0.*"
_BORDER = "border.txt"
_RESULT = "layout_rem_p0_0_quadrangulation.obj"


def programs_folder(files: Path) -> Path:
    return files / "bin" / ("windows-x64" if sys.platform == "win32" else "linux-x64")


class QuadEngine:
    def __init__(self, files: Path) -> None:
        self.files = files

    def rebuild(
        self, mesh: TriangleMesh, faces: int, work: Path, cancelled: Cancelled
    ) -> TriangleMesh:
        # The same surface with so many even triangles.
        if self.in_pieces(mesh):

            def alone(at: Path, points: numpy.ndarray, faces_: numpy.ndarray, share: int) -> Mesh:
                piece = TriangleMesh(points.tolist(), faces_.tolist())
                sides = *border_sides(piece), *crease_sides(points, faces_)
                made = points, faces_
                # The engine wears the rims of a thin sheet away unless it is told to keep them,
                # and elsewhere they would only make for more quads.
                for held in ((), sides):
                    found = self._rebuilt(piece, share, at, cancelled, held)
                    made = numpy.array(found.vertices), numpy.array(found.triangles)
                    if covers(made, (points, faces_)):
                        break
                return made

            given = numpy.array(mesh.vertices), numpy.array(mesh.triangles)
            points, triangles = rebuild_pieces(*given, faces, alone, work / "pieces")
            return TriangleMesh(
                tuple(map(tuple, points.tolist())), tuple(map(tuple, triangles.tolist()))
            )
        return self._rebuilt(mesh, faces, work, cancelled)

    def _rebuilt(
        self,
        mesh: TriangleMesh,
        faces: int,
        work: Path,
        cancelled: Cancelled,
        sides: tuple[Side, ...] = (),
    ) -> TriangleMesh:
        quadwild, _ = self._programs()
        work.mkdir(parents=True, exist_ok=True)
        _write_obj(work / "mesh.obj", mesh)
        _write_sharp(work / "mesh.sharp", sides or border_sides(mesh))
        (work / "rebuild.txt").write_text(_REBUILD, encoding="ascii")
        rebuilt = work / "mesh_rem.obj"
        with _expecting(rebuilt, "The engine could not prepare the surface"):
            run_program(
                [quadwild, "mesh.obj", "1", "rebuild.txt", "mesh.sharp"],
                work,
                cancelled,
                {"WF_SURFACE_FACES": str(faces)},
                LONGEST_SECONDS,
            )
        surface = _read_obj(rebuilt, "The engine could not prepare the surface")
        return TriangleMesh(surface.vertices, surface.faces)

    def trace(self, layout: Layout, work: Path, cancelled: Cancelled) -> TriangleMesh:
        # The surface divided into the patches the quads fill.
        quadwild, _ = self._programs()
        work.mkdir(parents=True, exist_ok=True)
        _write_layout(work, layout)
        (work / "keep.txt").write_text(_KEEP, encoding="ascii")
        found = work / _PATCHES
        pieces = _pieces(layout.mesh)
        with _expecting(found, "The engine could not trace the flow"):
            if pieces.max():
                trace_pieces(quadwild, work, pieces, _KEEP, cancelled)
            else:
                run_program(
                    [quadwild, "layout.obj", "2", "keep.txt", "layout.sharp", "layout.rosy"],
                    work,
                    cancelled,
                    longest=LONGEST_SECONDS,
                )
        surface = _read_obj(found, "The engine could not trace the flow")
        traced = TriangleMesh(surface.vertices, surface.faces)
        corners = _read_corners(work / _CORNERS_OF_EACH)
        enough = with_enough_corners(traced, _patches(work), corners)
        _write_corners(work / _CORNERS_OF_EACH, enough)
        return traced

    @staticmethod
    def in_pieces(mesh: TriangleMesh) -> bool:
        return bool(_pieces(mesh).max())

    def corners(self, traced: TriangleMesh, work: Path) -> list[int]:
        # The vertices where the sides of the patches `trace` left in the same folder end.
        found = {index for each in _read_corners(work / _CORNERS_OF_EACH) for index in each}
        around: dict[int, set[int]] = {}
        for triangle, patch in zip(traced.triangles, _patches(work), strict=True):
            for index in triangle:
                around.setdefault(index, set()).add(patch)
        return sorted(found | {index for index, patches in around.items() if len(patches) > 1})

    def copied(self, work: Path, target: Path) -> None:
        # What `trace` left there, for a `place` beside others.
        target.mkdir(parents=True, exist_ok=True)
        for path in work.glob(_TRACED):
            shutil.copyfile(path, target / path.name)

    def place(
        self,
        traced: TriangleMesh,
        target_quads: int,
        work: Path,
        cancelled: Cancelled,
        border: Sequence[tuple[float, float]] = (),
    ) -> QuadMesh:
        # Reads the files `trace` left in the same folder. `border` fixes how many quads go along
        # the open borders: for each vertex, how many there are up to it and all the way around.
        if not border and self.in_pieces(traced):

            def fill(at: Path, piece: Traced, quads: int) -> QuadMesh:
                write_traced(at, piece)
                return self._filled(
                    TriangleMesh(piece.points.tolist(), piece.triangles.tolist()),
                    quads,
                    at,
                    cancelled,
                )

            return place_pieces(read_traced(work), target_quads, fill, work / "pieces")
        return self._filled(traced, target_quads, work, cancelled, border)

    def _filled(
        self,
        traced: TriangleMesh,
        target_quads: int,
        work: Path,
        cancelled: Cancelled,
        border: Sequence[tuple[float, float]] = (),
    ) -> QuadMesh:
        _, quad_from_patches = self._programs()
        for name in _SETTINGS:
            shutil.copyfile(self.files / name, work / name)
        template = (self.files / "setup.txt").read_text(encoding="ascii")
        setup = setup_text(template, edge_scale(traced, target_quads))
        (work / "setup.txt").write_text(setup, encoding="ascii")
        settings = {"WF_TARGET_QUADS": str(target_quads)}
        if border:
            # The number of quads follows from the border.
            settings = {"WF_BORDER": _BORDER}
            lines = [f"{place:.6f} {whole:.0f}\n" for place, whole in border]
            (work / _BORDER).write_text("".join(lines), encoding="ascii")
        result = work / _RESULT
        with _expecting(result, "The engine could not place the quads"):
            run_program(
                [quad_from_patches, _PATCHES, "0", "setup.txt"],
                work,
                cancelled,
                settings,
                LONGEST_SECONDS,
            )
        return _read_obj(result, "The engine could not place the quads")

    def _programs(self) -> list[Path]:
        suffix = ".exe" if sys.platform == "win32" else ""
        programs = [programs_folder(self.files) / f"{name}{suffix}" for name in PROGRAMS]
        for program in programs:
            if not program.is_file():
                raise ProgramError(f"The retopology engine is not part of this build: {program}.")
            # Blender unpacks extensions without the permission to execute.
            mode = program.stat().st_mode
            if not mode & stat.S_IXUSR:
                with contextlib.suppress(OSError):
                    program.chmod(mode | stat.S_IXUSR)
        return programs


def _pieces(mesh: TriangleMesh) -> numpy.ndarray:
    return pieces_of(numpy.array(mesh.triangles), len(mesh.vertices))


@contextlib.contextmanager
def _expecting(output: Path, failure: str) -> Iterator[None]:
    # A file left by an earlier run must not pass for the result of this one.
    output.unlink(missing_ok=True)
    yield
    if not output.is_file():
        raise ProgramError(f"{failure}.")


def _write_obj(path: Path, mesh: TriangleMesh) -> None:
    with path.open("w", encoding="ascii", newline="\n") as stream:
        stream.writelines(f"v {x:.9g} {y:.9g} {z:.9g}\n" for x, y, z in mesh.vertices)
        stream.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in mesh.triangles)


def _write_sharp(path: Path, sides: Sequence[Side]) -> None:
    with path.open("w", encoding="ascii", newline="\n") as stream:
        stream.write(f"{len(sides)}\n")
        stream.writelines(f"{kind},{face},{corner}\n" for kind, face, corner in sides)


def _write_layout(work: Path, layout: Layout) -> None:
    _write_obj(work / "layout.obj", layout.mesh)
    _write_sharp(work / "layout.sharp", layout.sharp)
    with (work / "layout.rosy").open("w", encoding="ascii", newline="\n") as stream:
        stream.write(f"{len(layout.directions)}\n4\n")
        stream.writelines(f"{x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in layout.directions)


def _patches(work: Path) -> list[int]:
    # Of each triangle.
    return numpy.loadtxt(work / _PATCH_OF_EACH, dtype=int, skiprows=1, ndmin=1).tolist()


def _read_corners(path: Path) -> list[tuple[int, ...]]:
    # How many patches, then each one: how many corners and which.
    count, *numbers = map(int, path.read_text(encoding="ascii").split())
    corners, start = [], 0
    for _ in range(count):
        end = start + 1 + numbers[start]
        corners.append(tuple(numbers[start + 1 : end]))
        start = end
    return corners


def _write_corners(path: Path, corners: Sequence[tuple[int, ...]]) -> None:
    lines = [str(len(corners)), *(" ".join(map(str, (len(each), *each))) for each in corners)]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def _read_obj(path: Path, failure: str) -> QuadMesh:
    vertices, faces = [], []
    with path.open(encoding="ascii", errors="replace") as stream:
        for line in stream:
            kind, *values = line.split() or [""]
            if kind == "v":
                x, y, z = map(float, values[:3])
                vertices.append((x, y, z))
            elif kind == "f":
                faces.append(tuple(int(value.split("/")[0]) - 1 for value in values))
    if not faces:
        raise ProgramError(f"{failure}: the result has no faces.")
    return QuadMesh(tuple(vertices), tuple(faces))
