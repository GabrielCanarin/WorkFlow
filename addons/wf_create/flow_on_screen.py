# The lines on the mesh on screen, kept until one of them or the mesh changes: laying reflections on
# a large mesh takes a moment, and the view and the pen ask at every move of the mouse.
import bpy

from . import heat_reader
from .services.flow_lines import read_lines
from .services.shown_lines import ShownLine, shown_lines


class _Kept:
    key: tuple | None = None
    lines: tuple[ShownLine, ...] = ()


_kept = _Kept()


def lines_on_screen(source: bpy.types.Object, seen: bpy.types.Object) -> tuple[ShownLine, ...]:
    # seen: the mesh on screen with its modifiers.
    marks = tuple((line.points.tobytes(), line.closed, line.mirrors) for line in read_lines(source))
    key = heat_reader.mesh_key(seen, seen.data), marks
    if key != _kept.key:
        _kept.key, _kept.lines = key, tuple(shown_lines(source, seen))
    return _kept.lines


def forget() -> None:
    _kept.key, _kept.lines = None, ()
