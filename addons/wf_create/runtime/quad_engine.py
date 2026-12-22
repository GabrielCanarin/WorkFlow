# Runs the bundled retopology programs (ADR 0009): triangles in, quads out, through files in a
# folder of their own. Three steps: rebuild the surface, trace the layout, fill it with quads.
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

from ..core.quads import QuadMesh, TriangleMesh, edge_scale, setup_text, surface_faces
from .files import Cancelled
from .jobs import Report
from .processes import clean_environment, kill_tree, process_options

_POLL_SECONDS = 0.05
_LOG_LINES = 3
_REBUILD = "do_remesh 1\nsharp_feature_thr 35\nalpha 0.01\nscaleFact 1\n"
_KEEP = _REBUILD.replace("do_remesh 1", "do_remesh 0")
_SETTINGS = ("flow.json", "matching.json")
_RESULT = "layout_rem_p0_0_quadrangulation_smooth.obj"


class QuadEngineError(RuntimeError):
    pass


class QuadEngineCancelled(RuntimeError):  # noqa: N818 - a signal, not a failure
    pass


def programs_folder(files: Path) -> Path:
    return files / "bin" / ("windows-x64" if sys.platform == "win32" else "linux-x64")


class QuadEngine:
    def __init__(self, files: Path) -> None:
        self._files = files

    def quadrangulate(
        self,
        mesh: TriangleMesh,
        target_quads: int,
        work: Path,
        report: Report,
        cancelled: Cancelled,
    ) -> QuadMesh:
        surface = surface_faces(target_quads)
        self._program("quadwild")
        work.mkdir(parents=True, exist_ok=True)
        for name in _SETTINGS:
            shutil.copyfile(self._files / name, work / name)

        report(0.0, "Preparing the surface")
        _write_obj(work / "mesh.obj", mesh)
        (work / "mesh.sharp").write_text("0\n", encoding="ascii")
        (work / "rebuild.txt").write_text(_REBUILD, encoding="ascii")
        self._run(
            work,
            cancelled,
            ("quadwild", "mesh.obj", "1", "rebuild.txt", "mesh.sharp"),
            {"WF_SURFACE_FACES": str(surface)},
        )
        _expect(work / "mesh_rem.obj", "The engine could not prepare the surface")

        report(0.5, "Tracing the flow")
        for kind in ("obj", "sharp", "rosy"):
            (work / f"mesh_rem.{kind}").replace(work / f"layout.{kind}")
        (work / "keep.txt").write_text(_KEEP, encoding="ascii")
        self._run(
            work,
            cancelled,
            ("quadwild", "layout.obj", "2", "keep.txt", "layout.sharp", "layout.rosy"),
        )
        patches = _expect(work / "layout_rem_p0.obj", "The engine could not trace the flow")

        report(0.9, "Placing the quads")
        traced = _read_obj(patches)
        scale = edge_scale(TriangleMesh(traced.vertices, traced.faces), target_quads)
        template = (self._files / "setup.txt").read_text(encoding="ascii")
        (work / "setup.txt").write_text(setup_text(template, scale), encoding="ascii")
        self._run(
            work,
            cancelled,
            ("quad_from_patches", patches.name, "0", "setup.txt"),
            {"WF_TARGET_QUADS": str(target_quads)},
        )
        return _read_obj(_expect(work / _RESULT, "The engine could not place the quads"))

    def _run(
        self,
        work: Path,
        cancelled: Cancelled,
        command: tuple[str, ...],
        settings: dict[str, str] | None = None,
    ) -> None:
        # Names relative to the work folder: the programs misread paths with accents on Windows.
        program = self._program(command[0])
        log = work / "log.txt"
        with log.open("wb") as output:
            process = subprocess.Popen(
                [program, *command[1:]],
                cwd=work,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                env=clean_environment(settings),
                **process_options(),
            )
            while process.poll() is None:
                if cancelled():
                    kill_tree(process)
                    raise QuadEngineCancelled("Retopology cancelled.")
                time.sleep(_POLL_SECONDS)
        if process.returncode != 0:
            lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
            ending = " ".join(lines[-_LOG_LINES:])
            raise QuadEngineError(f"The engine stopped (code {process.returncode}): {ending}")

    def _program(self, name: str) -> Path:
        suffix = ".exe" if sys.platform == "win32" else ""
        program = programs_folder(self._files) / f"{name}{suffix}"
        if not program.is_file():
            raise QuadEngineError(f"The retopology engine is not part of this build: {program}.")
        # Blender unpacks extensions without the permission to execute.
        if not program.stat().st_mode & stat.S_IXUSR:
            program.chmod(program.stat().st_mode | stat.S_IXUSR)
        return program


def _expect(path: Path, message: str) -> Path:
    if not path.is_file():
        raise QuadEngineError(f"{message}.")
    return path


def _write_obj(path: Path, mesh: TriangleMesh) -> None:
    with path.open("w", encoding="ascii", newline="\n") as stream:
        stream.writelines(f"v {x:.9g} {y:.9g} {z:.9g}\n" for x, y, z in mesh.vertices)
        stream.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in mesh.triangles)


def _read_obj(path: Path) -> QuadMesh:
    vertices, faces = [], []
    with path.open(encoding="ascii", errors="replace") as stream:
        for line in stream:
            kind, *values = line.split() or [""]
            if kind == "v":
                x, y, z = map(float, values[:3])
                vertices.append((x, y, z))
            elif kind == "f":
                faces.append(tuple(int(value.split("/")[0]) - 1 for value in values))
    return QuadMesh(tuple(vertices), tuple(faces))
