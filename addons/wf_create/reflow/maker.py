# The finished quads of one shape: its surface made clean, its thin tubes taken off, the lines the
# rows follow, the engine, and the steps after it.
import contextlib
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Self

import bpy
import numpy

from ..core.mirror import Plane
from ..runtime.heat import Strokes
from ..runtime.path_run import PathTask, Stage
from ..runtime.programs import ProgramError
from ..runtime.shape_run import CleanShape, ShapeRun, sides_alike
from ..runtime.warm_engine import WarmEngine
from ..services.polylines import Line
from ..services.solid import Mesh
from ..services.step_files import loaded
from .by_hand import ByHand
from .cuts.unfolded import unfolded
from .cuts.unlike import borders_alike
from .faults import faults
from .guides.drawn import Drawn, all_lines
from .guides.hand_lines import led_by_hand, near_shape
from .guides.lines import few_lines
from .laying import Job, Laying
from .limbs.ease import eased
from .measure import quad_side
from .notes import Notes
from .pieces import Pieces
from .quad_mesh import QuadMesh
from .rings.circles import small_circles
from .rings.forms import soft_forms
from .rows.close import borders_of
from .shape import Shape, Surface
from .sizes import Sizes
from .steps import Body, finished_body
from .tubes.bare import Bare, without_tubes
from .tubes.join import JoinedTubes, joined
from .tubes.lay import LaidTube, laid_tubes
from .tubes.round_bodies import with_round_bodies

# When no step of a try is clean the engine is asked again: for a few more quads, and then with the
# other kind of guides.
_TRIES = (1.0, 1.015, 1.0)
# So many things wrong come from the shape: another try would only take time.
_HOPELESS = 100
# In per cent of its quads: what the engine is asked for a body without its tubes.
_FOR_A_BODY = 102


@dataclass(frozen=True)
class Made:
    # By quad the number of its tube, from one on; zero for the body.
    mesh: QuadMesh
    tubes: numpy.ndarray
    count: int
    # Places on the borders of the shape.
    borders: numpy.ndarray
    # Whether it was worked as loose pieces, and whether what is wrong comes from the shape itself.
    apart: bool
    hard: bool


class Maker:
    def __init__(self, task: PathTask, folder: Path, notes: Notes) -> None:
        self._task, self._folder, self._notes = task, folder, notes
        self._by_hand = ByHand.of(task)
        self._opened = contextlib.ExitStack()

    def __enter__(self) -> Self:
        with contextlib.ExitStack() as opened:
            blender = self._task.blender
            engine = opened.enter_context(WarmEngine(blender, self._folder / "engine"))
            shape = ShapeRun(blender, self._folder / "shape", engine.workers[2], lambda: False)
            self._shape = opened.enter_context(shape)
            self._beside = opened.enter_context(ThreadPoolExecutor(1))
            self._engine = Laying(engine, self._task, self._folder)
            self._opened = opened.pop_all()
        return self

    def __exit__(self, *failure: object) -> None:
        self._opened.__exit__(*failure)

    def made(self) -> Made:
        task = self._task
        mesh = task.points, task.triangles
        plane = min(task.planes, key=lambda plane: plane.axis, default=None)
        self._shape.begin(*mesh, () if plane is None else (plane,), task.count)
        count = task.count or self._shape.needed
        pieces = Pieces(*mesh, count, task.middle)
        if pieces.apart:
            return self._of_pieces(pieces, count, plane)
        return self._of_one_skin(mesh, count, plane)

    def _of_pieces(self, pieces: Pieces, count: int, plane: Plane | None) -> Made:
        # Both sides at once: one side alone, or one and its reflection, loses windows, bumpers and
        # hub caps of a car.
        self._notes.add(f"worked as {len(pieces.areas)} pieces")
        self._shape.begin(*pieces.laid_out, (), count)
        clean = self._shape.clean(count, sheets=True)
        known = plane if plane is not None and plane.axis == 0 else None
        self._by_hand = self._by_hand.on_pieces(pieces)
        body = self._body(self._job(pieces.laid_out, clean, count, known, apart=True), hard=True)
        laid = pieces.put_back(body.mesh)
        if known is not None:
            laid = pieces.both_alike(laid)
        borders = pieces.rims.reshape(-1, 3)
        return Made(laid.mesh, no_tubes(laid.mesh), count, borders, apart=True, hard=True)

    def _of_one_skin(self, mesh: Mesh, count: int, plane: Plane | None) -> Made:
        clean = self._shape.clean(count)
        in_layers = clean.closed is not None or clean.layers_need is not None
        hard = in_layers or self._task.middle is not None
        # Where there are thin tubes, what the engine does beside this search is for nothing.
        job, whole = self._job(mesh, clean, count, plane), None
        with self._notes.without("taking its thin tubes off"):
            whole = self._with_own_tubes(job, clean, hard)
        if whole is None:
            body = self._body(job, hard)
            whole = JoinedTubes(body.mesh, no_tubes(body.mesh))
        borders = borders_of(Surface.read(job.folder))
        return Made(whole.mesh, whole.tubes, count, borders, apart=False, hard=hard)

    def _job(
        self,
        mesh: Mesh,
        clean: CleanShape,
        count: int,
        plane: Plane | None,
        *,
        apart: bool = False,
    ) -> Job:
        file = clean.file.result()
        self._notes.begin(Stage.LINES)
        corners = self._shape.corners(file, clean.dense_quads)
        twin = self._shape.twin(file, clean, count, plane)
        if plane is None and (self._by_hand or self._task.cut_out):
            found = twin
            twin = self._beside.submit(lambda: self._told(found.result(), file, count))
        made = None if apart else plane
        given = mesh, clean.file, corners, twin, clean.rich, count, count, made, apart
        job = Job(*given, self._by_hand)
        self._engine.begin(job, count)
        return job

    def _told(self, twin: Path, clean: Path, count: int) -> Path:
        task = self._task
        if task.cut_out and not borders_alike((task.points, task.triangles), twin, count):
            _never_alike(twin)
        return self._as_asked(twin, clean, count) if self._by_hand else twin

    def _as_asked(self, twin: Path, clean: Path, count: int) -> Path:
        if share := self._by_hand.told_apart(twin, clean, count):
            self._notes.add(
                f"{100 * share:.0f}% of it has no equal across, with what was asked for"
            )
        return twin

    def _with_own_tubes(self, job: Job, clean: CleanShape, hard: bool) -> JoinedTubes | None:
        # The thin tubes laid as pieces of their own, beside the body made without them. Nothing
        # where there are none, or where something is wrong with them.
        surface = loaded(str(clean.file.result()))
        whole = surface["detailed"].astype(numpy.float64), surface["triangles"]
        bare = without_tubes(job.mesh, whole, job.count, bpy.data.scenes[0])
        if bare is None:
            return None
        quad = quad_side(*whole, job.count)
        tubes = laid_tubes(bare.points, bare.triangles, bare.tubes, quad)
        in_tubes = sum(len(tube.mesh.quads) for tube in tubes)
        if not tubes or in_tubes >= job.count:
            return None
        self._engine.stop()
        self._notes.add(f"{len(tubes)} thin tubes of {in_tubes} quads")
        body = self._body(self._bare_job(bare, clean, job, job.count - in_tubes), hard)
        return self._joined(body, tubes, in_tubes, job.count)

    def _bare_job(self, bare: Bare, clean: CleanShape, whole: Job, count: int) -> Job:
        folder = self._folder / "bare"
        folder.mkdir(exist_ok=True)
        file = folder / "clean.npz"
        numpy.savez(
            file,
            points=bare.plain,
            triangles=bare.triangles,
            detailed=bare.points,
            planes=numpy.zeros((0, 3)),
        )
        corners = self._shape.corners(file, clean.dense_quads)
        twin = self._shape.twin(file, clean, count, whole.plane).result()
        if self._by_hand and whole.plane is None:
            self._as_asked(twin, file, count)
        if not sides_alike(twin):
            _never_alike(twin)
        asked = count * _FOR_A_BODY // 100
        given = _known(file), corners, _known(twin)
        job = Job(bare.skin, *given, clean.rich, count, asked, whole.plane, by_hand=whole.by_hand)
        self._engine.begin(job, asked)
        return job

    def _joined(
        self, body: Body, tubes: Sequence[LaidTube], in_tubes: int, count: int
    ) -> JoinedTubes | None:
        meshes = [body.mesh]
        with self._notes.without("its round bodies"):
            laid = with_round_bodies(body.shape, body.mesh, in_tubes, count)
            meshes.insert(0, eased(body.shape, body.mesh, laid))
        self._notes.add("round bodies done")
        borders = borders_of(body.shape)
        for mesh in meshes:
            whole = joined(mesh, tubes, body.shape.quad)
            if not faults(whole.mesh, borders, whole.tubes).any():
                return whole
        self._notes.add("something is wrong with the tubes: they stay in the body")
        return None

    def _body(self, job: Job, hard: bool) -> Body:
        # The first try with nothing wrong, else the one with the least. A hard shape gets no other.
        surface = Surface.read(job.folder)
        alike = surface.mirror is not None
        lines = near_shape(job.by_hand.lines, surface, job.count)
        circles, lines = small_circles(lines, surface, job.count)
        few, best, failure = alike, None, None
        for number, more in enumerate(_TRIES):
            last = number == len(_TRIES) - 1
            few = not few if last else alike
            found, few = self._guides(surface, job, more, few=few, smooth=not last)
            guides = led_by_hand(found, lines, surface, round(job.count * more))
            try:
                body = self._tried(surface, guides, circles, job, more)
            except ProgramError as error:
                self._notes.add(f"try {number + 1} broke: {error}")
                failure = error
                continue
            self._notes.add(f"try {number + 1}: {body.wrong} wrong")
            if best is None or body.wrong < best.wrong:
                best = body
            if hard or not 0 < body.wrong < _HOPELESS:
                break
        if best is None:
            raise failure
        return best

    def _guides(
        self, surface: Surface, job: Job, more: float, *, few: bool, smooth: bool
    ) -> tuple[Drawn, bool]:
        # A smooth shape with two alike sides is led by a few strong lines, any other one by all its
        # corners. Also whether it is few.
        self._notes.begin(Stage.LINES)
        count = round(job.count * more)
        if few:
            with self._notes.without("a few strong lines"):
                if lines := few_lines(surface, count, smooth):
                    return Drawn(lines, lines, lines), True
        with self._notes.without("the lines of its corners"):
            return all_lines(surface, count, fine=job.rich), False
        return Drawn([], [], []), False

    def _tried(
        self, surface: Surface, guides: Drawn, circles: list[Line], job: Job, more: float
    ) -> Body:
        self._notes.begin(Stage.QUADS)
        forms = self._beside.submit(soft_forms, surface, round(job.count * more))
        laid = self._engine.laid(job, round(job.asked * more), guides)
        if self._task.cut_out and job.plane is not None:
            laid = unfolded(laid, job.plane)
        self._notes.begin(Stage.ROWS)
        shape = replace(Shape.of(surface, guides.lines, laid), circles=circles)
        if job.by_hand.strokes is not None:
            with self._notes.without("sizes as they were painted"):
                shape = replace(shape, sizes=self._painted(surface, job.by_hand.strokes))
        return finished_body(shape, laid, forms, self._notes)

    def _painted(self, surface: Surface, strokes: Strokes) -> Sizes:
        mesh, task = (surface.points, surface.triangles), self._task
        return Sizes.of(mesh, self._engine.heat, strokes, task.detail, task.relief)


def _never_alike(twin: Path) -> None:
    # The guides know no plane that is turned, so the shape is worked as one.
    known = loaded(str(twin))
    known |= {"alike": numpy.array(False), "apart": numpy.zeros_like(known["apart"])}
    numpy.savez(twin, **known)


def _known(file: Path) -> Future[Path]:
    known: Future[Path] = Future()
    known.set_result(file)
    return known


def no_tubes(mesh: QuadMesh) -> numpy.ndarray:
    return numpy.zeros(len(mesh.quads), dtype=numpy.int64)
