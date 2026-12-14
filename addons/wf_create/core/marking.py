# Points the user clicks on the Parts card's image: editor coordinates to image pixels (top-left
# origin, as SAM3 reads them), the point under the cursor, and one colour per part.
import math

type Pair = tuple[float, float]

PART_COLORS: tuple[tuple[float, float, float], ...] = (
    (0.95, 0.26, 0.21),
    (0.13, 0.59, 0.95),
    (0.30, 0.69, 0.31),
    (1.00, 0.76, 0.03),
    (0.61, 0.15, 0.69),
    (0.00, 0.74, 0.83),
    (1.00, 0.34, 0.13),
    (0.91, 0.12, 0.39),
)


def part_color(index: int) -> tuple[float, float, float]:
    return PART_COLORS[index % len(PART_COLORS)]


def to_pixel(view: Pair, size: tuple[int, int]) -> tuple[int, int] | None:
    # The Image Editor's view space runs 0 to 1 over the image with y up.
    u, v = view
    if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
        return None
    width, height = size
    return round(u * width), round((1.0 - v) * height)


def nearest_point(points: list[Pair], target: Pair, radius: float) -> int | None:
    best, best_distance = None, radius
    for index, point in enumerate(points):
        distance = math.dist(point, target)
        if distance <= best_distance:
            best, best_distance = index, distance
    return best
