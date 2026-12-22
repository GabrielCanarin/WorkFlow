# Reads the heat map of the mesh on screen in the background, once, and keeps it for the screen and
# for the next retopology. Drawing may not change anything, so the view only asks and a timer does
# the rest.
import contextlib
from dataclasses import dataclass, field

import bpy
import numpy
from mathutils import Matrix

from . import redraw, state
from .runtime.heat import Heat, Painting
from .runtime.jobs import Outcome
from .selection import selected_source, shown_mesh
from .services.mesh_data import vertex_normals, vertex_positions
from .services.retopology import few_places, read_surface
from .services.surface_topology import unit

_POLL_SECONDS = 0.1
# Enough to go back and forth between an original and its quads without reading again.
_KEPT = 4

# Which mesh it is and what tells that it changed.
Key = tuple[int, int, tuple[float, ...]]


@dataclass(frozen=True)
class _Reading:
    source: Key
    shown: Key
    run: state.Run[Painting]


@dataclass
class _Reader:
    maps: dict[Key, Heat] = field(default_factory=dict)
    levels: dict[Key, numpy.ndarray] = field(default_factory=dict)
    failed: set[Key] = field(default_factory=set)
    reading: _Reading | None = None

    def keep(self, reading: _Reading, painting: Painting) -> None:
        self.maps[reading.source] = painting.heat
        self.levels[reading.shown] = painting.shown
        for kept in (self.maps, self.levels):
            while len(kept) > _KEPT:
                del kept[next(iter(kept))]


_reader = _Reader()


def mesh_key(obj: bpy.types.Object, mesh: bpy.types.Mesh) -> Key:
    return obj.session_uid, len(mesh.vertices), few_places(mesh)


def levels(key: Key) -> numpy.ndarray | None:
    # How hot each vertex is at each relief. Asks for the map when it is not there yet.
    found = _reader.levels.get(key)
    if found is None and key not in _reader.failed:
        _ask()
    return found


def known_heat(source: bpy.types.Object, depsgraph: bpy.types.Depsgraph) -> Heat | None:
    return _reader.maps.get(mesh_key(source, source.evaluated_get(depsgraph).data))


def reading() -> bool:
    return _reader.reading is not None


def has_failed(obj: bpy.types.Object) -> bool:
    return any(key[0] == obj.session_uid for key in _reader.failed)


def forget(obj: bpy.types.Object) -> None:
    # Edited or sculpted, a mesh may keep the count and the places its key is made of.
    for kept in (_reader.maps, _reader.levels):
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
    shown = shown_mesh(context)
    mesh = shown.evaluated_get(depsgraph).data
    key = mesh_key(shown, mesh)
    if key in _reader.levels or key in _reader.failed:
        return
    surface = read_surface(source, depsgraph)
    places, facing = _in_the_engine(mesh, surface.to_local)
    original = mesh_key(source, source.evaluated_get(depsgraph).data)
    known = _reader.maps.get(original)
    run = state.start_heat(surface.points, surface.triangles, places, facing, known)
    if run is not None:
        _reader.reading = _Reading(original, key, run)
        redraw.redraw_views()


def _in_the_engine(mesh: bpy.types.Mesh, to_local: Matrix) -> tuple[numpy.ndarray, numpy.ndarray]:
    # The vertices in the space of the engine and the way they face there.
    to_engine, turned = numpy.array(to_local.inverted()), numpy.array(to_local)[:3, :3]
    places = vertex_positions(mesh) @ to_engine[:3, :3].T + to_engine[:3, 3]
    # A mirrored object turns its faces inside out.
    facing = vertex_normals(mesh) @ turned * numpy.sign(numpy.linalg.det(turned))
    return places, unit(facing)


def unregister() -> None:
    global _reader  # noqa: PLW0603 - the maps go with the add-on
    if bpy.app.timers.is_registered(check):
        bpy.app.timers.unregister(check)
    _reader = _Reader()
