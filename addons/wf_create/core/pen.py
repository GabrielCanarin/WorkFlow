# A pen that lags behind the mouse on a string, so a shaky hand still draws a calm line. Places are
# in pixels.
import math
from enum import Enum

Place = tuple[float, float]

STRING = 18.0
# A stroke that comes back this close to its start closes, once it went this far away from it.
_CLOSES, _LONG_ENOUGH = 24.0, 120.0
SHORTEST = 14.0


class FlowTool(Enum):
    NONE = "None"
    DRAW = "Draw"
    CUT = "Cut"


def pulled(pen: Place, mouse: Place, string: float) -> Place:
    away = math.dist(pen, mouse)
    if away <= string:
        return pen
    share = (away - string) / away
    return pen[0] + (mouse[0] - pen[0]) * share, pen[1] + (mouse[1] - pen[1]) * share


def closes(start: Place, pen: Place, travelled: float, scale: float) -> bool:
    return travelled > _LONG_ENOUGH * scale and math.dist(start, pen) <= _CLOSES * scale
