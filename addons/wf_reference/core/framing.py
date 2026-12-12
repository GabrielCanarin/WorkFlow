# Pure math that sizes and places a reference image so it stands on the ground facing a view.
import math
from dataclasses import dataclass
from enum import Enum

Vector3 = tuple[float, float, float]


class View(Enum):
    FRONT = "FRONT"
    SIDE = "SIDE"
    TOP = "TOP"


@dataclass(frozen=True)
class PixelSize:
    width: int
    height: int

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"Image size must be positive, got {self.width}x{self.height}.")

    @property
    def aspect(self) -> float:
        return self.width / self.height


@dataclass(frozen=True)
class Placement:
    display_size: float
    location: Vector3
    rotation: Vector3


_ROTATIONS: dict[View, Vector3] = {
    View.FRONT: (math.pi / 2, 0.0, 0.0),
    View.SIDE: (math.pi / 2, 0.0, math.pi / 2),
    View.TOP: (0.0, 0.0, 0.0),
}


def place(pixels: PixelSize, target_height: float, view: View) -> Placement:
    if target_height <= 0:
        raise ValueError(f"Target height must be positive, got {target_height}.")

    display_size = target_height * max(1.0, pixels.aspect)
    lift = 0.0 if view is View.TOP else target_height / 2
    return Placement(
        display_size=display_size,
        location=(0.0, 0.0, lift),
        rotation=_ROTATIONS[view],
    )
