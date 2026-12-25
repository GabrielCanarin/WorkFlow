# Copies what was painted on a high poly to its low poly, in a background Blender: every map it has
# and one with the detail the low poly lost.
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy

from ..core.texture_graph import MapKind
from .files import Cancelled
from .jobs import Report
from .programs import run_program

_WORKER = Path(__file__).resolve().parents[1] / "texture_worker.py"
_MESSAGE = "Copying to the low poly"
# How fast the bar moves: Blender does not say how far it is.
_SECONDS = 20.0


@dataclass(frozen=True)
class TextureCopy:
    # The file with both meshes. The maps go beside it.
    blend: Path
    size: int
    # A Blender that runs the script and the arguments that come after.
    blender: tuple[str, ...]


@dataclass(frozen=True)
class CopiedMaps:
    maps: dict[MapKind, Path]
    # Where each corner of the low poly lies on the maps, when it had no UV.
    places: numpy.ndarray | None


def copy_maps(task: TextureCopy, report: Report, cancelled: Cancelled) -> CopiedMaps:
    work, start = task.blend.parent, time.monotonic()

    def still_wanted() -> bool:
        report(1 - math.exp((start - time.monotonic()) / _SECONDS), _MESSAGE)
        return cancelled()

    command = [*task.blender, str(_WORKER), "--", task.blend.name, str(task.size)]
    run_program(command, work, still_wanted)
    maps = {kind: work / f"{kind}.png" for kind in MapKind}
    places = work / "places.npy"
    return CopiedMaps(
        {kind: path for kind, path in maps.items() if path.is_file()},
        numpy.load(places) if places.is_file() else None,
    )
