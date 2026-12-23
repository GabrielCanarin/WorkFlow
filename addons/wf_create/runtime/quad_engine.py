# Runs the bundled retopology programs (ADR 0009): triangles in, quads out, through files in a
# folder of their own. Three steps: rebuild the surface, trace the layout, fill it with quads.
import contextlib
import shutil
import stat
import subprocess
import sys
import time
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy
from mathutils.kdtree import KDTree

from ..core.patches import with_enough_corners
from ..core.quads import (
    Layout,
    QuadMesh,
    Side,
    TriangleMesh,
    border_sides,
    edge_scale,
    setup_text,
    surface_faces,
)
from .files import Cancelled
from .processes import clean_environment, kill_tree, process_options

PROGRAMS = ("quadwild", "quad_from_patches")

_POLL_SECONDS = 0.05
_LOG_LINES = 3
# The engine gives up on the number of quads when it comes down slowly, never while it climbs, so
# its first try has quads this many times too large.
_FIRST_TRY = 2.6
_COMMON = "sharp_feature_thr 35\nalpha 0.01\nscaleFact 1\n"
_REBUILD = f"do_remesh 1\n{_COMMON}compute_field 0\n"
_KEEP = f"do_remesh 0\n{_COMMON}"
_SETTINGS = ("flow.json", "matching.json")
_PATCHES = "layout_rem_p0.obj"
_PATCH_OF_EACH = "layout_rem_p0.patch"
_CORNERS_OF_EACH = "layout_rem_p0.corners"
_SIZES = "layout_rem_p0.sizing"
# Not the smoothed one: smoothing pulls what is between two close lines across them.
_RESULT = "layout_rem_p0_0_quadrangulation.obj"


class QuadEngineError(RuntimeError):
    pass


class QuadEngineStoppedError(QuadEngineError):
    # A program gave up on what it was given. Something simpler may work.
    pass


class QuadEngineCancelled(RuntimeError):  # noqa: N818 - a signal, not a failure
    pass


def programs_folder(files: Path) -> Path:
    return files / "bin" / ("windows-x64" if sys.platform == "win32" else "linux-x64")


class QuadEngine:
    def __init__(self, files: Path) -> None:
        self.files = files

    def rebuild(
        self, mesh: TriangleMesh, target_quads: int, work: Path, cancelled: Cancelled
    ) -> TriangleMesh:
        # The same surface with even triangles, as many as the quads need.
        quadwild, _ = self._programs()
        work.mkdir(parents=True, exist_ok=True)
        _write_obj(work / "mesh.obj", mesh)
        _write_sharp(work / "mesh.sharp", border_sides(mesh))
        (work / "rebuild.txt").write_text(_REBUILD, encoding="ascii")
        rebuilt = work / "mesh_rem.obj"
        with _expecting(rebuilt, "The engine could not prepare the surface"):
            run_step(
                [quadwild, "mesh.obj", "1", "rebuild.txt", "mesh.sharp"],
                work,
                cancelled,
                {"WF_SURFACE_FACES": str(surface_faces(target_quads))},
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
        with _expecting(found, "The engine could not trace the flow"):
            run_step(
                [quadwild, "layout.obj", "2", "keep.txt", "layout.sharp", "layout.rosy"],
                work,
                cancelled,
            )
        surface = _read_obj(found, "The engine could not trace the flow")
        traced = TriangleMesh(surface.vertices, surface.faces)
        patches = numpy.loadtxt(work / _PATCH_OF_EACH, dtype=int, skiprows=1, ndmin=1)
        corners = _read_corners(work / _CORNERS_OF_EACH)
        enough = with_enough_corners(traced, patches.tolist(), corners)
        _write_corners(work / _CORNERS_OF_EACH, enough)
        (work / _SIZES).unlink(missing_ok=True)
        if layout.sizes:
            numpy.savetxt(work / _SIZES, _traced_sizes(layout, traced, patches), fmt="%.4f")
        return traced

    def place(
        self, traced: TriangleMesh, target_quads: int, work: Path, cancelled: Cancelled
    ) -> QuadMesh:
        # Reads the files `trace` left in the same folder.
        _, quad_from_patches = self._programs()
        for name in _SETTINGS:
            shutil.copyfile(self.files / name, work / name)
        template = (self.files / "setup.txt").read_text(encoding="ascii")
        setup = setup_text(template, edge_scale(traced, target_quads))
        (work / "setup.txt").write_text(setup, encoding="ascii")
        result = work / _RESULT
        with _expecting(result, "The engine could not place the quads"):
            run_step(
                [quad_from_patches, _PATCHES, "0", "setup.txt"],
                work,
                cancelled,
                {"WF_TARGET_QUADS": str(target_quads)},
            )
        return _read_obj(result, "The engine could not place the quads")

    def _programs(self) -> list[Path]:
        suffix = ".exe" if sys.platform == "win32" else ""
        programs = [programs_folder(self.files) / f"{name}{suffix}" for name in PROGRAMS]
        for program in programs:
            if not program.is_file():
                raise QuadEngineError(
                    f"The retopology engine is not part of this build: {program}."
                )
            # Blender unpacks extensions without the permission to execute.
            mode = program.stat().st_mode
            if not mode & stat.S_IXUSR:
                with contextlib.suppress(OSError):
                    program.chmod(mode | stat.S_IXUSR)
        return programs


@contextlib.contextmanager
def _expecting(output: Path, failure: str) -> Iterator[None]:
    # A file left by an earlier run must not pass for the result of this one.
    output.unlink(missing_ok=True)
    yield
    if not output.is_file():
        raise QuadEngineError(f"{failure}.")


def run_step(
    command: Sequence[Path | str],
    work: Path,
    cancelled: Cancelled,
    settings: dict[str, str] | None = None,
) -> None:
    # File names relative to the work folder: the programs misread paths with accents on Windows.
    log = work / "log.txt"
    with log.open("wb") as output:
        try:
            process = subprocess.Popen(
                command,
                cwd=work,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                env=clean_environment(settings),
                **process_options(),
            )
        except OSError as error:
            raise QuadEngineError(f"The retopology engine could not start: {error}.") from error
        try:
            while process.poll() is None:
                if cancelled():
                    raise QuadEngineCancelled("Retopology cancelled.")
                time.sleep(_POLL_SECONDS)
        finally:
            if process.poll() is None:
                kill_tree(process)
    if process.returncode != 0:
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
        ending = " ".join(lines[-_LOG_LINES:])
        raise QuadEngineStoppedError(f"The engine stopped (code {process.returncode}): {ending}")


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


def _traced_sizes(layout: Layout, traced: TriangleMesh, patches: numpy.ndarray) -> numpy.ndarray:
    # One for each triangle. Tracing numbers the vertices again, moves them a little and adds some.
    tree = KDTree(len(layout.mesh.vertices))
    for index, place in enumerate(layout.mesh.vertices):
        tree.insert(place, index)
    tree.balance()
    match = [tree.find(place)[1] for place in traced.vertices]
    places = numpy.array(traced.vertices)
    corners = numpy.array(traced.triangles)
    sizes = numpy.log(numpy.array(layout.sizes))[match][corners].mean(axis=1)
    first, second, third = places[corners].transpose(1, 0, 2)
    areas = numpy.linalg.norm(numpy.cross(second - first, third - first), axis=1)
    # The engine takes the mean of each patch, where many small triangles would count too much.
    whole = numpy.maximum(numpy.bincount(patches, areas), 1e-30)
    sizes = numpy.exp((numpy.bincount(patches, areas * sizes) / whole)[patches])
    too_many = (areas / sizes**2).sum() / max(areas.sum(), 1e-30)
    return sizes * too_many**0.5 * _FIRST_TRY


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
        raise QuadEngineError(f"{failure}: the result has no faces.")
    return QuadMesh(tuple(vertices), tuple(faces))
