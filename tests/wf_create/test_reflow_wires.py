import numpy
import pytest
from quad_doubles import needs_engine
from reflow_wires import WIRE, bent

from wf_create.reflow.tubes.bare import corner_normals
from wf_create.reflow.tubes.cells import Cells
from wf_create.reflow.tubes.search import TubeLine
from wf_create.reflow.tubes.wires import balls_in, tube_of, without_details

pytestmark = [pytest.mark.blender, needs_engine]


def line_of(length: float, radius: float = WIRE, uneven: float = 0.0, tip: bool = False):
    points = numpy.zeros((101, 3))
    points[:, 0] = numpy.linspace(0, length, 101)
    radii = radius * (1 + uneven * numpy.where(numpy.arange(101) % 2, 1.0, -1.0))
    radii[-1] = radius
    ends = (None, numpy.array([length + radius, 0, 0]) if tip else None)
    return TubeLine(points, radii, numpy.ones(101), False, ends)


@pytest.mark.parametrize(
    "line",
    [line_of(30), line_of(50, uneven=0.3), line_of(50, radius=0.3)],
    ids=["a rod", "a finger", "thinner than the quads"],
)
def test_without_details_takes_nothing_without_a_wire(line: TubeLine):
    assert without_details([line], quad=1.0) == []


def test_without_details_takes_rods_and_pegs_beside_a_wire():
    wire, rod, peg = line_of(50), line_of(20, uneven=0.2), line_of(5, tip=True)
    short, finger = line_of(10), line_of(20, uneven=0.3, tip=True)

    taken = without_details([wire, short, rod, finger, peg], quad=1.0)

    assert [line.length for line in taken] == [wire.length, rod.length, peg.length]


def test_tube_of_reads_the_oval_of_the_walls():
    line = line_of(20)
    points, triangles = bent(line.points, numpy.full(101, WIRE))
    points[:, 1] *= 1.2
    points[:, 2] *= 0.8
    normals = corner_normals(points, triangles)

    tube = tube_of(line, points, normals, Cells(points, 1.0))

    angles = numpy.linspace(0, 2 * numpy.pi, 24, endpoint=False)
    mean, cosine, sine = tube.ovals[len(tube.ovals) // 2]
    away = mean + cosine * numpy.cos(2 * angles) + sine * numpy.sin(2 * angles)
    assert away.max() == pytest.approx(1.2, abs=0.05)
    assert away.min() == pytest.approx(0.8, abs=0.05)
    assert tube.radius == pytest.approx(1.0, abs=0.05)


def test_tube_of_falls_back_on_the_radius_where_no_wall_is_seen():
    points = numpy.full((4, 3), 100.0)

    tube = tube_of(line_of(20), points, points, Cells(points, 1.0))

    assert tube.radius == WIRE
    assert numpy.ptp(tube.ovals, axis=0).max() < 1e-12


def test_balls_in_fill_a_tube_up_to_its_tip():
    points = numpy.full((4, 3), 100.0)
    tube = tube_of(line_of(20, tip=True), points, points, Cells(points, 1.0))

    balls = balls_in(tube)

    steps = numpy.linalg.norm(numpy.diff(balls[:, :3], axis=0), axis=1)
    assert balls[-1, 0] == 21
    assert steps.max() <= 0.2 * WIRE
    assert (balls[:, 3] == WIRE).all()
