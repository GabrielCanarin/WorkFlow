# The brush of the heat map over the mesh on screen: where it is, what it would do there and the
# stroke it is making. The operators move it and the view draws it. It holds no datablock between
# two events but the mesh of the running stroke.
from dataclasses import dataclass, replace

import bpy
from mathutils import Matrix

from . import heat_reader
from .core.heat import Brush, level_shares
from .on_screen import brush_in_hand
from .selection import selected_source, shown_mesh
from .services.brush_aim import dab_under
from .services.heat_paint import Dab
from .services.heat_stroke import Stroke, can_be_painted, keep_stroke
from .services.retopology import mirror_planes

# How much each touch does at full strength.
_TOUCH = 0.5


@dataclass(frozen=True)
class Aim:
    brush: Brush
    # Shift turns more quads into fewer.
    fewer: bool
    painting: bool
    key: heat_reader.Key
    to_local: Matrix
    # The places it reaches with their goal, the reflections too. None beside the mesh.
    dabs: tuple[Dab, ...]


class _Aiming:
    aim: Aim | None = None


_aiming = _Aiming()


def aim() -> Aim | None:
    return _aiming.aim


def put_away() -> None:
    _aiming.aim = None


class Hand:
    def __init__(self, context: bpy.types.Context) -> None:
        source = selected_source(context)
        if not can_be_painted(source):
            raise ValueError("This mesh belongs to another file and cannot be painted.")
        self._brush = brush_in_hand(context)
        self._target = shown_mesh(context)
        self._seen = self._target.evaluated_get(context.evaluated_depsgraph_get())
        self._key = heat_reader.mesh_key(self._target, self._seen.data)
        shown = heat_reader.shown(self._key)
        if shown is None:
            failed = heat_reader.has_failed(self._key)
            state = "could not be read" if failed else "is still being read"
            raise ValueError(f"The heat map {state}.")
        mirrored = context.window_manager.wf_create.brush_mirror
        shares = level_shares(source.wf_create_retopology.relief / 100)
        self._to_local = shown.to_local
        self._stroke = Stroke(
            shown.ground(),
            heat_reader.paint_of(self._key, self._seen.data),
            lambda chosen: shown.levels[chosen] @ shares,
            mirror_planes(source, shown.to_local) if mirrored else (),
        )

    def aim(
        self,
        context: bpy.types.Context,
        place: tuple[float, float],
        fewer: bool,
        painting: bool = False,
    ) -> None:
        dab = self._dab(context, place)
        reached = [] if dab is None else self._stroke.reached(dab, self._goal(fewer))
        _aiming.aim = Aim(
            self._brush, fewer, painting, self._key, self._to_local.copy(), tuple(reached)
        )

    def paint(
        self,
        context: bpy.types.Context,
        places: list[tuple[float, float]],
        fewer: bool,
        pressure: float,
    ) -> None:
        share = _TOUCH * context.window_manager.wf_create.brush_strength / 100 * pressure
        for place in places:
            dab = self._dab(context, place)
            if dab is not None:
                self._stroke.bring(replace(dab, share=share), self._goal(fewer))
        heat_reader.show_stroke(self._key, self._stroke.paint)

    def keep(self, context: bpy.types.Context) -> bool:
        # Whether there was anything to keep: a stroke beside the mesh leaves no mark on it.
        if self._stroke.is_empty:
            return False
        keep_stroke(self._stroke, selected_source(context), self._target, self._to_local)
        return True

    def _goal(self, fewer: bool) -> float | None:
        return None if self._brush is Brush.BLEND else float(not fewer)

    def _dab(self, context: bpy.types.Context, place: tuple[float, float]) -> Dab | None:
        size = context.window_manager.wf_create.brush_size
        eye = context.region, context.region_data
        return dab_under(self._seen, self._to_local, eye, place, size)
