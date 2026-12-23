# The settings of a retopology beside its size, as shares from 0 to 1, and what each step makes of
# them. Half way is what suits most meshes.
from dataclasses import astuple, dataclass

# The creases are shown on the mesh before anything is generated, so there is one set per step.
CREASE_STEPS = 10
_MIDDLE = 0.5
# How many times more (or less) a surface must bend at both ends of the slider.
_CREASE_RANGE = 3.0
_ROOM_RANGE = 2.0
# The way around the largest hole to close, in quads, and how many rounds take the bumps out.
_LARGEST_HOLE, _MOST_ROUNDS = 32.0, 10


@dataclass(frozen=True)
class Tuning:
    creases: float = _MIDDLE
    loops: float = _MIDDLE
    holes: float = _MIDDLE
    smooth: float = 0.0

    def __post_init__(self) -> None:
        if not all(0 <= share <= 1 for share in astuple(self)):
            raise ValueError(f"The settings go between 0 and 1, got {astuple(self)}.")


def crease_step(share: float) -> int:
    return round(share * CREASE_STEPS)


def crease_bar(share: float) -> float | None:
    # How many times more than usual a surface must bend to be a crease. None looks for none.
    step = crease_step(share)
    return _around_the_middle(_CREASE_RANGE, step / CREASE_STEPS) if step else None


def ring_room(share: float) -> float | None:
    # How many times the usual room is left between closed loops. None holds none closed.
    return _around_the_middle(_ROOM_RANGE, share) if share else None


def largest_hole(share: float) -> float:
    return _LARGEST_HOLE * share**2


def smoothing_rounds(share: float) -> int:
    return round(share * _MOST_ROUNDS)


def _around_the_middle(reach: float, share: float) -> float:
    return reach ** ((_MIDDLE - share) / _MIDDLE)
