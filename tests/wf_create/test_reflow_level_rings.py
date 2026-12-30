import numpy
import pytest
from quad_doubles import needs_engine
from surface_shapes import cube, cylinder

from wf_create.core.mirror import Plane
from wf_create.reflow.guides.level_rings import level_rings
from wf_create.reflow.guides.taken import Taken

pytestmark = [pytest.mark.blender, needs_engine]

QUAD = 0.25
# Far beside the shape, so that all of it is on one side.
BESIDE = Plane(0, -5.0)


def tube(height: float) -> tuple[numpy.ndarray, numpy.ndarray]:
    # A cylinder with round ends, which narrow to a hole of half a quad.
    surface = cylinder(60, int(height * 10), height)
    points = surface.points
    inside = numpy.minimum(points[:, 2], height - points[:, 2]) + 0.01
    points[:, :2] *= numpy.sqrt(1 - numpy.maximum(1 - inside, 0) ** 2)[:, None]
    return points, surface.triangles


def test_level_rings_go_round_a_tube():
    rings = level_rings(*tube(20.0), QUAD, Taken(), BESIDE)

    one_side = rings[: len(rings) // 2]
    heights = numpy.sort([ring.points[:, 2].mean() for ring in one_side])
    assert len(heights) >= 3
    assert numpy.diff(heights).min() > 14 * QUAD
    for ring in one_side:
        assert ring.closed
        # The field starts from a place beside the end, so the first rings lean a little.
        assert numpy.ptp(ring.points[:, 2]) < 3 * QUAD
        assert numpy.linalg.norm(ring.points[:, :2], axis=1) == pytest.approx(1, abs=0.1)


def test_level_rings_are_the_same_on_both_sides():
    rings = level_rings(*tube(20.0), QUAD, Taken(), BESIDE)

    half = len(rings) // 2
    for ring, other in zip(rings[:half], rings[half:], strict=True):
        assert numpy.array_equal(other.points, ring.points[::-1] * [-1, 1, 1] - [10, 0, 0])


def test_level_rings_leave_room_for_the_lines_that_are_there():
    along = numpy.linspace((1, 0, 0), (1, 0, 20), 400)

    rings = level_rings(*tube(20.0), QUAD, Taken([along]), BESIDE)

    assert rings
    assert not any(ring.closed for ring in rings)
    for ring in rings[: len(rings) // 2]:
        assert numpy.linalg.norm(ring.points[:, :2] - [1, 0], axis=1).min() > 1.7 * QUAD


def test_level_rings_need_a_limb():
    box = cube(20)

    assert level_rings(box.points, box.triangles, QUAD, Taken(), BESIDE) == []
