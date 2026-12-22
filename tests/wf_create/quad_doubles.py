# A torus, the real retopology engine when this machine built it, and stand-ins for its programs.
import math
import os
import shutil
import stat
from pathlib import Path

import pytest

import wf_create
from wf_create.core.quads import TriangleMesh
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


def silent(_progress: float, _message: str) -> None:
    pass


def never() -> bool:
    return False


PREPARE = "for kind in obj sharp rosy; do echo > mesh_rem.$kind; done"
TRIANGLE = "printf 'v 0 0 0\\nv 1 0 0\\nv 0 1 0\\nf 1 2 3\\n'"
QUAD = "printf 'v 0 0 0\\nv 1 0 0\\nv 1 1 0\\nv 0 1 0\\nf 1 2 3 4\\n'"
RESULT = "layout_rem_p0_0_quadrangulation_smooth.obj"


def steps(prepare: str = PREPARE, trace: str = "", place: str = "") -> str:
    return f"""case "$2" in
1) {prepare or ":"} ;;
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
