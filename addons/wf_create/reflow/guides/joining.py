# Corner lines that go on in one another across a small gap, joined into longer ones.
from dataclasses import dataclass

from ...services.polylines import Line
from .open_ends import Meeting, OpenEnds, run_together

# As cosines: how well two ends face each other and how well the way over the gap follows one of
# them. Over less than this share of the gap allowed the way over says nothing.
_FACING, _AHEAD, _CLOSE = 0.75, 0.6, 0.35


@dataclass(frozen=True)
class Corner:
    line: Line
    # In degrees, how much the surface turns across it.
    bend: float


def joined(corners: list[Corner], gap: float) -> list[Corner]:
    # The nearest two ends that may meet go first.
    closed = [corner for corner in corners if corner.line.closed]
    corners = [corner for corner in corners if not corner.line.closed]
    # Every two lines that meet make one more.
    ends = OpenEnds(2 * len(corners), Meeting(gap, _FACING, _AHEAD, _CLOSE * gap))
    gone = set()
    for number, corner in enumerate(corners):
        ends.add(number, corner.line.points)
    while pair := ends.next_pair():
        first, second = (corners[end // 2] for end in pair)
        gone |= {end // 2 for end in pair}
        points = run_together(first.line.points, second.line.points, pair)
        bend = first.bend * len(first.line.points) + second.bend * len(second.line.points)
        ends.add(len(corners), points)
        corners.append(Corner(Line(points), bend / len(points)))
    return [corner for at, corner in enumerate(corners) if at not in gone] + closed
