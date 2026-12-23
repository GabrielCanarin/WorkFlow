# Finds the creases of the selected mesh in the background and tells which ones were erased.
# Drawing may not change anything, so the view only asks and a timer does the rest.
import contextlib
from dataclasses import dataclass, field

import bpy
import numpy
from mathutils import Matrix

from . import completion, heat_reader, redraw, state
from .core.mirror import Plane
from .core.tuning import followed_creases
from .runtime.jobs import Outcome
from .runtime.retopology import Shape
from .selection import selected_source
from .services.erased_creases import are_erased, toggled
from .services.polylines import Line, reflected
from .services.retopology import needs_measuring, read_surface, tuning_of
from .services.saved_lines import Kind, lines_in_engine, store_lines

_POLL_SECONDS = 0.25
# Enough to try a few sizes and come back to the first one.
_KEPT = 6

# The mesh and what its shape is made for: other quads give other creases.
Key = tuple[heat_reader.Key, heat_reader.Purpose]


@dataclass(frozen=True)
class Crease:
    # In the space of the mesh. Its reflections have the same number.
    number: int
    points: numpy.ndarray
    erased: bool


@dataclass
class _Found:
    # In the space of the engine, on the part that is made.
    lines: list[Line]
    quad: float
    planes: tuple[Plane, ...]
    to_local: Matrix
    # Every line with its reflections, where the mesh is.
    placed: list[tuple[int, numpy.ndarray]]
    # What was erased when it was last looked up, and which lines that takes away.
    looked_up: tuple[bytes, list[bool]] | None = None

    def erased(self, source: bpy.types.Object) -> list[bool]:
        gone = lines_in_engine(source, self.to_local, Kind.ERASED)
        mark = b"".join(line.points.tobytes() for line in gone)
        if self.looked_up is None or self.looked_up[0] != mark:
            self.looked_up = mark, are_erased(self.lines, gone, self.planes, self.quad)
        return self.looked_up[1]


@dataclass(frozen=True)
class _Reading:
    key: Key
    # The same as in the key, but in the space of the engine.
    purpose: heat_reader.Purpose
    to_local: Matrix
    run: state.Run[Shape]


@dataclass
class _Reader:
    found: dict[Key, _Found] = field(default_factory=dict)
    failed: set[Key] = field(default_factory=set)
    reading: _Reading | None = None
    # What the view missed the last time it was drawn: nothing is read for a tab that was closed.
    asked: Key | None = None
    # What the last check saw: a slider being dragged is somewhere else every time.
    seen: Key | None = None


_reader = _Reader()


def creases(source: bpy.types.Object, depsgraph: bpy.types.Depsgraph) -> list[Crease] | None:
    # The ones the settings ask for. Asks for them when they are not there yet.
    key = _key(source, depsgraph)
    found = _reader.found.get(key)
    if found is None:
        if key not in _reader.failed:
            _ask(key)
        return None
    erased = found.erased(source)
    followed = followed_creases(tuning_of(source).creases, len(found.lines))
    return [
        Crease(number, points, erased[number])
        for number, points in found.placed
        if number < followed
    ]


def toggle(source: bpy.types.Object, depsgraph: bpy.types.Depsgraph, number: int) -> None:
    # Erases the crease, or brings it back.
    found = _reader.found[_key(source, depsgraph)]
    before = lines_in_engine(source, found.to_local, Kind.ERASED)
    after = toggled(found.lines[number], before, found.planes, found.quad)
    placed = [Line(_moved(line.points, found.to_local), line.closed) for line in after]
    store_lines(source, placed, Kind.ERASED)


def has_failed(source: bpy.types.Object, depsgraph: bpy.types.Depsgraph) -> bool:
    return _key(source, depsgraph) in _reader.failed


def _key(source: bpy.types.Object, depsgraph: bpy.types.Depsgraph) -> Key:
    # The space of the engine is not known before the whole mesh is read, and the mesh tells it.
    mesh = source.evaluated_get(depsgraph).data
    return heat_reader.mesh_key(source, mesh), heat_reader.purpose_of(source, Matrix())


def _ask(key: Key) -> None:
    _reader.asked = key
    if not bpy.app.timers.is_registered(check):
        bpy.app.timers.register(check, first_interval=0)


def check() -> float | None:
    if state.crease_job is None:
        return None
    waiting = False
    with contextlib.suppress(ValueError):
        waiting = _look(bpy.context)
    return _POLL_SECONDS if waiting or _reader.reading is not None else None


def _look(context: bpy.types.Context) -> bool:
    # Whether there is something left to start.
    if _reader.reading is not None and not state.crease_job.snapshot().running:
        _finish(_reader.reading)
    source = selected_source(context)
    if context.mode != "OBJECT" or needs_measuring(source) or completion.quads_are_coming():
        # The run that makes the quads needs the whole machine, and leaves the shape to read.
        state.crease_job.cancel()
        return False
    depsgraph = context.evaluated_depsgraph_get()
    key = _key(source, depsgraph)
    settled, _reader.seen = key == _reader.seen, key
    if key in _reader.found or key in _reader.failed:
        return False
    if _reader.reading is not None:
        if _reader.reading.key != key:
            state.crease_job.cancel()
        return True
    if key != _reader.asked:
        return False
    if settled:
        _start(source, depsgraph, key)
    return True


def _start(source: bpy.types.Object, depsgraph: bpy.types.Depsgraph, key: Key) -> None:
    surface = read_surface(source, depsgraph)
    purpose = heat_reader.purpose_of(source, surface.to_local)
    quads, planes, _ = purpose
    run = state.start_creases(
        surface.points,
        surface.triangles,
        quads,
        planes,
        tuning=tuning_of(source),
        shape=heat_reader.known_shape(key[0], purpose),
    )
    if run is not None:
        _reader.reading = _Reading(key, purpose, surface.to_local, run)
        redraw.redraw_views()


def _finish(reading: _Reading) -> None:
    _reader.reading = None
    outcome = state.crease_job.snapshot().outcome
    if outcome is Outcome.DONE:
        shape = reading.run.result
        heat_reader.keep_shape(reading.key[0], reading.purpose, shape)
        _reader.found[reading.key] = _on_the_mesh(shape, reading)
        while len(_reader.found) > _KEPT:
            del _reader.found[next(iter(_reader.found))]
    elif outcome is Outcome.FAILED:
        _reader.failed.add(reading.key)
    redraw.redraw_views()


def _on_the_mesh(shape: Shape, reading: _Reading) -> _Found:
    _, planes, _ = reading.purpose
    lines = [Line(points, closed) for points, closed in shape.creases.each()]
    whole = [(number, line.points) for number, line in enumerate(lines)]
    for plane in planes:
        whole += [(number, reflected(points, plane)) for number, points in whole]
    placed = [(number, _moved(points, reading.to_local)) for number, points in whole]
    return _Found(lines, shape.quad, planes, reading.to_local, placed)


def _moved(points: numpy.ndarray, to: Matrix) -> numpy.ndarray:
    placed = numpy.array(to)
    return points @ placed[:3, :3].T + placed[:3, 3]


def unregister() -> None:
    global _reader  # noqa: PLW0603 - the creases go with the add-on
    if bpy.app.timers.is_registered(check):
        bpy.app.timers.unregister(check)
    _reader = _Reader()
