# The parts that the cuts divide the mesh into, for the view to tint. Dividing a large mesh takes a
# moment: drawing only asks for it, and it is done beside Blender from a timer.
from dataclasses import dataclass

import bpy
import numpy
from mathutils import Matrix

from . import heat_reader, redraw, state
from .runtime.jobs import Outcome
from .selection import selected_source
from .services.flow_cuts import cuts_in_engine
from .services.flow_lines import mirrors_on
from .services.mesh_data import triangle_corners, vertex_positions
from .services.sections import Divided
from .services.surface_topology import in_one_place

_POLL_SECONDS = 0.1
# As a share of the size of a mesh: vertices this close are one.
_SAME_PLACE = 1e-6
# So many quads tell which parts are too small to be any, when the user lets the shape decide.
_ABOUT = 2_500

Key = tuple[heat_reader.Key, int, tuple]


@dataclass(frozen=True)
class Parts:
    key: Key
    points: numpy.ndarray
    triangles: numpy.ndarray
    # By triangle the number of its part. All are 0 where no cut goes through.
    shades: numpy.ndarray


class _Kept:
    parts: Parts | None = None
    # What is being divided now, and what came of it.
    asked: Key | None = None
    made: Parts | None = None


_kept = _Kept()


def parts_on_screen(source: bpy.types.Object, evaluated: bpy.types.Object) -> Parts | None:
    # The last ones of the same mesh until the new ones are there.
    if not any(line.cut for line in source.wf_create_retopology.lines):
        return None
    key = _key_of(source, evaluated)
    if (_kept.parts is None or _kept.parts.key != key) and not bpy.app.timers.is_registered(check):
        bpy.app.timers.register(check, first_interval=0)
    return _kept.parts if _kept.parts is not None and _kept.parts.key[0] == key[0] else None


def check() -> float | None:
    job = state.parts_job
    if job is None:
        return None
    if _kept.asked is not None:
        if job.snapshot().running:
            return _POLL_SECONDS
        _finish(job.snapshot().outcome)
    try:
        source = selected_source(bpy.context)
    except ValueError:
        return None
    _start(source, bpy.context.evaluated_depsgraph_get())
    return None if _kept.asked is None else _POLL_SECONDS


def _finish(outcome: Outcome) -> None:
    _kept.parts = _kept.made
    if outcome is not Outcome.DONE:
        # Nothing to tint, and not tried again until something changes.
        nothing = numpy.zeros((0, 3))
        _kept.parts = Parts(_kept.asked, nothing, nothing, numpy.zeros(0))
    _kept.asked = _kept.made = None
    redraw.redraw_views()


def _start(source: bpy.types.Object, depsgraph: bpy.types.Depsgraph) -> None:
    evaluated = source.evaluated_get(depsgraph)
    key, settings = _key_of(source, evaluated), source.wf_create_retopology
    if _kept.parts is not None and _kept.parts.key == key:
        return
    on = mirrors_on(source)[:1]
    cuts = cuts_in_engine(source, Matrix(), on)
    if not cuts:
        return
    points = vertex_positions(evaluated.data).astype(numpy.float64)
    triangles = triangle_corners(evaluated.data)
    count = _ABOUT if settings.auto_quads else settings.quads

    def work(*_reporting: object) -> None:
        first, same = in_one_place(points, _SAME_PLACE)
        divided = Divided.of(points[first], same[triangles], cuts, *(on or (None,)), count)
        if divided is None:
            _kept.made = Parts(key, points, triangles, numpy.zeros(len(triangles), dtype=int))
        else:
            shades = divided.shades()[divided.own]
            _kept.made = Parts(key, divided.points, divided.triangles, shades)

    if state.parts_job.start(work):
        _kept.asked = key


def _key_of(source: bpy.types.Object, evaluated: bpy.types.Object) -> Key:
    settings = source.wf_create_retopology
    marks = tuple(
        (len(line.places), line.closed, tuple(line.mirror), *line.places[0].place)
        for line in settings.lines
        if line.cut
    )
    asked = 0 if settings.auto_quads else settings.quads
    return (
        heat_reader.mesh_key(source, evaluated.data),
        asked,
        (marks, tuple(settings.mirror), tuple(settings.mirror_below)),
    )


def unregister() -> None:
    if bpy.app.timers.is_registered(check):
        bpy.app.timers.unregister(check)
    _kept.parts = _kept.asked = _kept.made = None
