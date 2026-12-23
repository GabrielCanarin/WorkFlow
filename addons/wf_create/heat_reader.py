# Reads the heat map of the mesh on screen in the background, once, and keeps it for the screen and
# for the next retopology. Drawing may not change anything, so the view only asks and a timer does
# the rest.
import contextlib
from dataclasses import dataclass, field

import bpy
import numpy
from mathutils import Matrix

from . import redraw, state
from .core.mirror import Plane
from .core.quads import TriangleMesh
from .runtime.heat import Heat, Painting
from .runtime.jobs import Outcome
from .selection import selected_source, shown_mesh
from .services.heat_paint import Ground, read_paint, unpainted
from .services.retopology import few_places, in_the_engine, mirror_planes, read_surface

_POLL_SECONDS = 0.1
# Enough to go back and forth between an original and its quads without reading again.
_KEPT = 4
_SCALE_DIGITS = 5

# Which mesh it is and what tells that it changed: how often it was edited, its vertices or how it
# is stretched.
Key = tuple[int, int, int, tuple[float, ...], tuple[float, ...]]
# What a surface was rebuilt for: the number of quads, the mirror planes and the holes to close.
Purpose = tuple[int, tuple[Plane, ...], float]


@dataclass(frozen=True)
class _Reading:
    source: Key
    shown: Key
    # Where the vertices are in the space of the engine and which way they face.
    ground: tuple[numpy.ndarray, numpy.ndarray]
    to_local: Matrix
    run: state.Run[Painting]


@dataclass
class Shown:
    # A mesh on screen: how hot each vertex is at each relief, and what it takes to paint on it.
    levels: numpy.ndarray
    to_local: Matrix
    _places: numpy.ndarray
    _facing: numpy.ndarray
    _ground: Ground | None = None

    def ground(self) -> Ground:
        # Only when somebody paints: a large mesh takes a moment.
        if self._ground is None:
            self._ground = Ground(self._places, self._facing)
        return self._ground


@dataclass
class _Reader:
    maps: dict[Key, Heat] = field(default_factory=dict)
    shown: dict[Key, Shown] = field(default_factory=dict)
    surfaces: dict[Key, tuple[Purpose, TriangleMesh]] = field(default_factory=dict)
    failed: set[Key] = field(default_factory=set)
    # Edited or sculpted, a mesh may keep the count and the places its key is made of. What was
    # read from it before is then kept under a key nobody asks for.
    edits: dict[int, int] = field(default_factory=dict)
    reading: _Reading | None = None
    # What a stroke that is not over yet has painted, and how many times it changed.
    live: tuple[Key, numpy.ndarray] | None = None
    changes: int = 0

    def keep(self, reading: _Reading, painting: Painting) -> None:
        self.maps[reading.source] = painting.heat
        self.shown[reading.shown] = Shown(painting.shown, reading.to_local, *reading.ground)
        for kept in (self.maps, self.shown):
            while len(kept) > _KEPT:
                del kept[next(iter(kept))]


_reader = _Reader()


def mesh_key(obj: bpy.types.Object, mesh: bpy.types.Mesh) -> Key:
    scale = obj.matrix_world.to_scale()
    largest = max(map(abs, scale)) or 1.0
    stretch = tuple(round(share / largest, _SCALE_DIGITS) for share in scale)
    edits = _reader.edits.get(obj.session_uid, 0)
    return obj.session_uid, edits, len(mesh.vertices), few_places(mesh), stretch


def shown(key: Key) -> Shown | None:
    # Asks for the map when it is not there yet.
    found = _reader.shown.get(key)
    if found is None and key not in _reader.failed:
        _ask()
    return found


def show_stroke(key: Key, paint: numpy.ndarray) -> None:
    _reader.live = key, paint
    _reader.changes += 1


def end_stroke() -> None:
    _reader.live = None


def paint_stamp(key: Key, mark: int) -> tuple[int, int]:
    # Another one when the paint of the mesh is no longer the same. `mark` tells the saved ones.
    is_live = _reader.live is not None and _reader.live[0] == key
    return (mark, _reader.changes) if is_live else (mark, 0)


def paint_of(key: Key, mesh: bpy.types.Mesh) -> numpy.ndarray:
    if _reader.live is not None and _reader.live[0] == key:
        return _reader.live[1]
    paint = read_paint(mesh)
    return unpainted(len(mesh.vertices)) if paint is None else paint


def known_heat(source: bpy.types.Object, depsgraph: bpy.types.Depsgraph) -> Heat | None:
    return _reader.maps.get(mesh_key(source, source.evaluated_get(depsgraph).data))


def purpose_of(source: bpy.types.Object, to_local: Matrix) -> Purpose:
    settings = source.wf_create_retopology
    return settings.quads, mirror_planes(source, to_local), settings.holes / 100


def known_surface(key: Key, purpose: Purpose) -> TriangleMesh | None:
    made_for, surface = _reader.surfaces.get(key, (None, None))
    return surface if made_for == purpose else None


def keep_surface(key: Key, purpose: Purpose, surface: TriangleMesh) -> None:
    # Only the last one: moving a slider and generating again is what it is for.
    _reader.surfaces = {key: (purpose, surface)}


def reading() -> bool:
    return _reader.reading is not None


def has_failed(key: Key) -> bool:
    return key in _reader.failed


def forget(obj: bpy.types.Object) -> None:
    _reader.edits[obj.session_uid] = _reader.edits.get(obj.session_uid, 0) + 1
    for kept in (_reader.maps, _reader.shown, _reader.surfaces):
        for key in [key for key in kept if key[0] == obj.session_uid]:
            del kept[key]
    _reader.failed = {key for key in _reader.failed if key[0] != obj.session_uid}


def _ask() -> None:
    if not bpy.app.timers.is_registered(check):
        bpy.app.timers.register(check, first_interval=0)


def check() -> float | None:
    if state.heat_job is None:
        return None
    if _reader.reading is not None:
        if state.heat_job.snapshot().running:
            return _POLL_SECONDS
        _finish(_reader.reading)
    with contextlib.suppress(ValueError):
        _start(bpy.context)
    return _POLL_SECONDS if _reader.reading is not None else None


def _finish(reading: _Reading) -> None:
    _reader.reading = None
    if state.heat_job.snapshot().outcome is Outcome.DONE:
        _reader.keep(reading, reading.run.result)
    else:
        _reader.failed.add(reading.shown)
    redraw.redraw_views()


def _start(context: bpy.types.Context) -> None:
    source = selected_source(context)
    if context.mode != "OBJECT":
        return
    depsgraph = context.evaluated_depsgraph_get()
    target = shown_mesh(context)
    mesh = target.evaluated_get(depsgraph).data
    key = mesh_key(target, mesh)
    if key in _reader.shown or key in _reader.failed:
        return
    surface = read_surface(source, depsgraph)
    places, facing = in_the_engine(mesh, surface.to_local)
    original = mesh_key(source, source.evaluated_get(depsgraph).data)
    known = _reader.maps.get(original)
    run = state.start_heat(surface.points, surface.triangles, places, facing, known)
    if run is not None:
        _reader.reading = _Reading(original, key, (places, facing), surface.to_local, run)
        redraw.redraw_views()


def unregister() -> None:
    global _reader  # noqa: PLW0603 - the maps go with the add-on
    if bpy.app.timers.is_registered(check):
        bpy.app.timers.unregister(check)
    _reader = _Reader()
