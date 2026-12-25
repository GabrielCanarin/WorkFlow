# A torus, the real retopology engine when this machine built it, and stand-ins for its programs.
import math
import os
import shutil
import stat
from pathlib import Path

import pytest

import wf_create
from wf_create.core.quads import Layout, QuadMesh, TriangleMesh, surface_faces
from wf_create.runtime.files import Cancelled
from wf_create.runtime.quad_engine import QuadEngine, programs_folder

ENGINE_FILES = Path(wf_create.__file__).parent / "quad_engine"
BUILT = programs_folder(ENGINE_FILES).is_dir()
REQUIRED = "WF_REQUIRE_QUAD_ENGINE" in os.environ

needs_engine = pytest.mark.skipif(
    not BUILT and not REQUIRED,
    reason="run scripts/build_retopology_engine.py to test the real engine",
)


def torus(around: int = 96, across: int = 48) -> TriangleMesh:
    points = []
    for i in range(around):
        for j in range(across):
            a, b = math.tau * i / around, math.tau * j / across
            ring = 1 + 0.4 * math.cos(b)
            points.append((ring * math.cos(a), ring * math.sin(a), 0.4 * math.sin(b)))
    triangles = []
    for i in range(around):
        for j in range(across):
            p, q = i * across, (i + 1) % around * across
            k = (j + 1) % across
            triangles += [(p + j, q + j, q + k), (p + j, q + k, p + k)]
    return TriangleMesh(tuple(points), tuple(triangles))


def around_the_ring(mesh: TriangleMesh) -> Layout:
    directions = []
    for corners in mesh.triangles:
        x, y, _ = (sum(mesh.vertices[corner][axis] for corner in corners) for axis in range(3))
        length = math.hypot(x, y)
        directions.append((-y / length, x / length, 0.0))
    return Layout(mesh, (), tuple(directions))


def quadrangulate(
    engine: QuadEngine, mesh: TriangleMesh, target: int, work: Path, cancelled: Cancelled
) -> QuadMesh:
    rebuilt = engine.rebuild(mesh, surface_faces(target), work, cancelled)
    traced = engine.trace(around_the_ring(rebuilt), work, cancelled)
    return engine.place(traced, target, work, cancelled)


def silent(_progress: float, _message: str) -> None:
    pass


def never() -> bool:
    return False


REBUILD = "cp mesh.obj mesh_rem.obj"
TRIANGLE = "printf 'v 0 0 0\\nv 1 0 0\\nv 0 1 0\\nf 1 2 3\\n'"
QUAD = "printf 'v 0 0 0\\nv 1 0 0\\nv 1 1 0\\nv 0 1 0\\nf 1 2 3 4\\n'"
CORNERS = "printf '1\\n3\\n0\\n1\\n2\\n' > layout_rem_p0.corners"
PATCH = f"printf '1\\n0\\n' > layout_rem_p0.patch; {CORNERS}"
TRACED = f"{TRIANGLE} > layout_rem_p0.obj; {PATCH}"
RESULT = "layout_rem_p0_0_quadrangulation.obj"


def steps(rebuild: str = REBUILD, trace: str = "", place: str = "") -> str:
    return f"""case "$2" in
1) {rebuild or ":"} ;;
2) {trace or ":"} ;;
0) {place or ":"} ;;
esac"""


def script_engine(files: Path, script: str, *, executable: bool = True) -> QuadEngine:
    # Stands in for the compiled programs, to reach the paths the real ones do not take.
    if os.name == "nt":
        pytest.skip("the stand-in programs are shell scripts")
    folder = programs_folder(files)
    folder.mkdir(parents=True)
    for name in ("flow.json", "matching.json", "setup.txt"):
        shutil.copyfile(ENGINE_FILES / name, files / name)
    for name in ("quadwild", "quad_from_patches"):
        program = folder / name
        program.write_text(f"#!/bin/sh\n{script}\n")
        program.chmod(stat.S_IRWXU if executable else stat.S_IRUSR | stat.S_IWUSR)
    return QuadEngine(files)
