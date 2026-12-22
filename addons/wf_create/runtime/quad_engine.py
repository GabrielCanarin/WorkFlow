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

from ..core.quads import QuadMesh, TriangleMesh, edge_scale, setup_text, surface_faces
from .files import Cancelled
from .jobs import Report
from .processes import clean_environment, kill_tree, process_options

PROGRAMS = ("quadwild", "quad_from_patches")

_POLL_SECONDS = 0.05
_LOG_LINES = 3
_REBUILD = "do_remesh 1\nsharp_feature_thr 35\nalpha 0.01\nscaleFact 1\n"
_KEEP = _REBUILD.replace("do_remesh 1", "do_remesh 0")
_SETTINGS = ("flow.json", "matching.json")
_SURFACE_KINDS = ("obj", "sharp", "rosy")
_RESULT = "layout_rem_p0_0_quadrangulation_smooth.obj"


class QuadEngineError(RuntimeError):
    pass


class QuadEngineCancelled(RuntimeError):  # noqa: N818 - a signal, not a failure
    pass


def programs_folder(files: Path) -> Path:
    return files / "bin" / ("windows-x64" if sys.platform == "win32" else "linux-x64")


class QuadEngine:
    def __init__(self, files: Path) -> None:
        self.files = files

    def quadrangulate(
        self,
        mesh: TriangleMesh,
        target_quads: int,
        work: Path,
        report: Report,
        cancelled: Cancelled,
    ) -> QuadMesh:
        surface = surface_faces(target_quads)
        quadwild, quad_from_patches = self._programs()
        work.mkdir(parents=True, exist_ok=True)
        for name in _SETTINGS:
            shutil.copyfile(self.files / name, work / name)

        report(0.0, "Preparing the surface")
        _write_obj(work / "mesh.obj", mesh)
        (work / "mesh.sharp").write_text("0\n", encoding="ascii")
        (work / "rebuild.txt").write_text(_REBUILD, encoding="ascii")
        prepared = [work / f"mesh_rem.{kind}" for kind in _SURFACE_KINDS]
        with _expecting(prepared, "The engine could not prepare the surface"):
            run_step(
                [quadwild, "mesh.obj", "1", "rebuild.txt", "mesh.sharp"],
                work,
                cancelled,
                {"WF_SURFACE_FACES": str(surface)},
            )

        report(0.5, "Tracing the flow")
        for path in prepared:
            path.replace(work / f"layout{path.suffix}")
        (work / "keep.txt").write_text(_KEEP, encoding="ascii")
        patches = work / "layout_rem_p0.obj"
        with _expecting([patches], "The engine could not trace the flow"):
            run_step(
                [quadwild, "layout.obj", "2", "keep.txt", "layout.sharp", "layout.rosy"],
                work,
                cancelled,
            )
        traced = _read_obj(patches, "The engine could not trace the flow")

        report(0.9, "Placing the quads")
        scale = edge_scale(TriangleMesh(traced.vertices, traced.faces), target_quads)
        template = (self.files / "setup.txt").read_text(encoding="ascii")
        (work / "setup.txt").write_text(setup_text(template, scale), encoding="ascii")
        result = work / _RESULT
        with _expecting([result], "The engine could not place the quads"):
            run_step(
                [quad_from_patches, patches.name, "0", "setup.txt"],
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
def _expecting(outputs: list[Path], failure: str) -> Iterator[None]:
    # A file left by an earlier run must not pass for the result of this one.
    for path in outputs:
        path.unlink(missing_ok=True)
    yield
    if not all(path.is_file() for path in outputs):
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
        raise QuadEngineError(f"The engine stopped (code {process.returncode}): {ending}")


def _write_obj(path: Path, mesh: TriangleMesh) -> None:
    with path.open("w", encoding="ascii", newline="\n") as stream:
        stream.writelines(f"v {x:.9g} {y:.9g} {z:.9g}\n" for x, y, z in mesh.vertices)
        stream.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in mesh.triangles)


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
