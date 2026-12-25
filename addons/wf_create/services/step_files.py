# What the steps of a retopology hand on to each other: files with arrays by name.
from collections.abc import Mapping

import numpy

from .heat_paint import sampled_paint

Saved = Mapping[str, numpy.ndarray]


def loaded(path: str) -> dict[str, numpy.ndarray]:
    with numpy.load(path) as saved:
        return dict(saved)


def paint_on(original: Saved, places: numpy.ndarray, facing: numpy.ndarray) -> numpy.ndarray | None:
    # What the user painted on the original, or None.
    if "paint" not in original:
        return None
    painted = (original[name] for name in ("points", "facing", "paint"))
    return sampled_paint(*painted, places, facing)
