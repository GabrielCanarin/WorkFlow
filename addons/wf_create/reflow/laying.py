# The first quads of a shape: the engine lays them along the guides. It starts before the guides are
# known, because the first part of its work does not need them.
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path

import numpy

from ..core.mirror import Plane
from ..runtime.path_run import PathTask
from ..runtime.retopology import Quads, Retopology
from ..runtime.shape_files import ShapeFiles
from ..runtime.warm_engine import WarmEngine
from ..services.solid import Mesh
from ..services.step_files import SIDE_GUIDES, WHOLE_GUIDES, WIDTH_GUIDES, saved_lines
from .by_hand import ByHand
from .guides.drawn import Drawn
from .quad_mesh import QuadMesh

# The small forms make the quads that much smaller where there are few of them.
_FEW_QUADS = 1 / 0.75
# Narrow strips, as loose pieces have them, take about so many times the quads of their area.
_STRIPS = 1.15
# With so many times the quads the user asked for, or those the shape needs, the engine is asked
# again for that much less.
_TOO_MANY, _FAR_TOO_MANY = 1.05, 1.2
# With more than so many times, it is the strips: they take as many whatever is asked for.
_ALL_STRIPS = 1.5


@dataclass(frozen=True)
class Job:
    # What the engine is given, and what is known of its surface, or will be.
    mesh: Mesh
    clean: Future[Path]
    corners: Future[Path]
    twin: Future[Path]
    # Far more quads than the shape needs.
    rich: bool
    # How many quads the body is to have, and how many the engine is asked for.
    count: int
    asked: int
    # The mirror, where only one side of it is made.
    plane: Plane | None = None
    # Loose pieces: both sides are made in one go.
    apart: bool = False
    by_hand: ByHand = field(default_factory=ByHand)

    @property
    def folder(self) -> Path:
        # Once all of it is known.
        self.corners.result()
        self.twin.result()
        return self.clean.result().parent


@dataclass(frozen=True)
class _Run:
    job: Job
    asked: int
    guides: Future[Path]
    quads: Future[Quads]


class Laying:
    def __init__(self, engine: WarmEngine, task: PathTask, folder: Path) -> None:
        # folder: where the guides are kept.
        self._engine, self._task, self._folder = engine, task, folder
        self._waiting: _Run | None = None

    @property
    def heat(self) -> Path:
        # Where the engine wrote what it knows of the detail, when it was asked to follow it.
        return self._engine.folder / "heat.npz"

    def begin(self, job: Job, asked: int) -> None:
        guides: Future[Path] = Future()
        self._waiting = _Run(job, asked, guides, self._started(job, asked, guides))

    def stop(self) -> None:
        self._engine.stop()
        self._waiting = None

    def laid(self, job: Job, asked: int, guides: Drawn) -> QuadMesh:
        run = self._waiting
        if run is None or run.job is not job or run.asked != asked:
            self.begin(job, asked)
            run = self._waiting
        self._waiting = None
        run.guides.set_result(self._saved(guides))
        mesh = _mesh(run.quads.result())
        fewer = self._fewer(job, asked, len(mesh.quads))
        if fewer is None:
            return mesh
        other = _mesh(self._started(job, fewer, run.guides).result())
        return min((mesh, other), key=lambda each: abs(len(each.quads) - asked))

    def _started(self, job: Job, asked: int, guides: Future[Path]) -> Future[Quads]:
        task = self._task
        twin = None if job.apart else job.twin
        return self._engine.start(
            Retopology(
                *job.mesh,
                round(asked / _STRIPS) if job.apart else asked,
                task.blender,
                task.engine_files,
                self._folder,
                () if job.plane is None else (job.plane,),
                detail=task.detail if job.rich else min(1.0, _FEW_QUADS * task.detail),
                relief=task.relief,
                cut_out=task.cut_out,
                heat=task.heat,
                # The guides have the lines already.
                strokes=job.by_hand.strokes,
                shape=ShapeFiles(job.clean, job.corners, twin, guides),
            )
        )

    def _fewer(self, job: Job, asked: int, came: int) -> int | None:
        # How many to ask for instead, where far too many came.
        if not job.apart:
            return None
        task = self._task
        most = _TOO_MANY if task.exact and task.count else _FAR_TOO_MANY
        if not most * asked < came < _ALL_STRIPS * asked:
            return None
        return round(asked * asked / came)

    def _saved(self, guides: Drawn) -> Path:
        file = self._folder / "guides.npz"
        numpy.savez(
            file,
            **saved_lines(WIDTH_GUIDES, guides.lines),
            **saved_lines(SIDE_GUIDES, guides.shared_field),
            **saved_lines(WHOLE_GUIDES, guides.field),
        )
        return file


def _mesh(quads: Quads) -> QuadMesh:
    points = numpy.asarray(quads.points, dtype=numpy.float64)
    return QuadMesh(points, numpy.asarray(quads.faces, dtype=numpy.int64))
