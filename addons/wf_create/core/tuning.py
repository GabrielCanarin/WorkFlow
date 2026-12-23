# The settings of a retopology beside its size, as shares from 0 to 1, and what each step makes of
# them.
import math
from dataclasses import astuple, dataclass

# The way around the largest hole to close, in quads, and how many rounds take the bumps out.
_LARGEST_HOLE, _MOST_ROUNDS = 32.0, 10


@dataclass(frozen=True)
class Tuning:
    holes: float = 0.5
    smooth: float = 0.0
    creases: float = 1.0

    def __post_init__(self) -> None:
        if not all(0 <= share <= 1 for share in astuple(self)):
            raise ValueError(f"The settings go between 0 and 1, got {astuple(self)}.")


def largest_hole(share: float) -> float:
    return _LARGEST_HOLE * share**2


def followed_creases(share: float, found: int) -> int:
    # How many of the creases guide the quads, counted from the longest one.
    return math.ceil(round(share * found, 6))


def smoothing_rounds(share: float) -> int:
    return round(share * _MOST_ROUNDS)
