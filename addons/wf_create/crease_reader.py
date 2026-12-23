# Finds the creases of the selected mesh in the background, once for every step of their slider, so
# that moving it only changes which lines are shown. Drawing may not change anything, so the view
# only asks and a timer does the rest.
import contextlib
from dataclasses import dataclass, field

import bpy
import numpy
from mathutils import Matrix

from . import completion, heat_reader, redraw, state
from .core.tuning import crease_step
from .runtime.jobs import Outcome
from .runtime.retopology import Creases
from .selection import selected_source
from .services.polylines import reflected
from .services.retopology import needs_measuring, read_surface, tuning_of

_POLL_SECONDS = 0.25
# Enough to try a few sizes and come back to the first one.
_KEPT = 6

# The mesh and what its surface is rebuilt for: other quads give other creases.
Key = tuple[heat_reader.Key, heat_reader.Purpose]
Lines = tuple[numpy.ndarray, ...]


@dataclass(frozen=True)
class _Reading:
    key: Key
    # The same as in the key, but in the space of the engine.
    purpose: heat_reader.Purpose
    to_local: Matrix
    run: state.Run[Creases]


@dataclass
class _Reader:
    # In the space of the mesh, with their reflections.
    found: dict[Key, tuple[Lines, ...]] = field(default_factory=dict)
    failed: set[Key] = field(default_factory=set)
    reading: _Reading | None = None
    # What the view missed the last time it was drawn: nothing is read for a tab that was closed.
    asked: Key | None = None
    # What the last check saw: a slider being dragged is somewhere else every time.
    seen: Key | None = None


_reader = _Reader()


def creases(source: bpy.types.Object, depsgraph: bpy.types.Depsgraph) -> Lines | None:
    # Those the quads would follow now. Asks for them when they are not there yet.
    step = crease_step(source.wf_create_retopology.creases / 100)
    if not step:
        return ()
    key = _key(source, depsgraph)
    found = _reader.found.get(key)
    if found is None:
        if key not in _reader.failed:
            _ask(key)
        return None
    return found[step]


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
        # The run that makes the quads needs the whole machine, and leaves the surface to read.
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
    # The map brings a lighter copy of the mesh, which is as good to start from.
    if settled and not heat_reader.reading():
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
        heat=heat_reader.known_heat(source, depsgraph),
        rebuilt=heat_reader.known_surface(key[0], purpose),
    )
    if run is not None:
        _reader.reading = _Reading(key, purpose, surface.to_local, run)
        redraw.redraw_views()


def _finish(reading: _Reading) -> None:
    _reader.reading = None
    outcome = state.crease_job.snapshot().outcome
    if outcome is Outcome.DONE:
        found = reading.run.result
        heat_reader.keep_surface(reading.key[0], reading.purpose, found.rebuilt)
        _reader.found[reading.key] = tuple(_on_the_mesh(lines, reading) for lines in found.steps)
        while len(_reader.found) > _KEPT:
            del _reader.found[next(iter(_reader.found))]
    elif outcome is Outcome.FAILED:
        _reader.failed.add(reading.key)
    redraw.redraw_views()


def _on_the_mesh(lines: Lines, reading: _Reading) -> Lines:
    _, planes, _ = reading.purpose
    whole = list(lines)
    for plane in planes:
        whole += [reflected(points, plane) for points in whole]
    placed = numpy.array(reading.to_local)
    return tuple(points @ placed[:3, :3].T + placed[:3, 3] for points in whole)


def unregister() -> None:
    global _reader  # noqa: PLW0603 - the creases go with the add-on
    if bpy.app.timers.is_registered(check):
        bpy.app.timers.unregister(check)
    _reader = _Reader()
