import numpy
import pytest
from quad_sheets import walls_of
from thin_tube import rim_at, thin_tube

from wf_create.services.polylines import resampled
from wf_create.services.surface_fit import folded_vertices, unheld
from wf_create.services.surface_grid import Grid
from wf_create.services.surface_seated import Bed, seated_row

pytestmark = pytest.mark.blender

AROUND, ALONG = 40, 14
RIM = numpy.arange(AROUND) + ALONG * AROUND


@pytest.fixture
def tube():
    points, quads = thin_tube(AROUND, ALONG)
    bed = Bed(Grid.of(quads, len(points)), walls_of(*thin_tube(200, 40)), unheld)
    return points, bed


def sunk(points, much):
    points = points.copy()
    points[RIM[5:12], 2] -= much
    return points


def seated(points, bed, taken=None):
    taken = numpy.zeros(len(points), dtype=bool) if taken is None else taken
    row = [*RIM.tolist(), int(RIM[0])]
    return seated_row(points, row, resampled(rim_at(2.0), 0.02), taken, bed)


def test_seated_row_goes_onto_its_rim_at_once(tube):
    points, bed = tube

    made = seated(sunk(points, 0.12), bed)

    assert made[RIM, 2] == pytest.approx(2, abs=0.01)
    assert not folded_vertices(made, bed.grid.quads).any()


def test_seated_row_that_is_on_its_rim_stays(tube):
    points, bed = tube

    assert seated(points, bed) is points


def test_seated_row_moves_no_vertex_of_a_more_important_one(tube):
    points, bed = tube
    points = sunk(points, 0.12)
    taken = numpy.zeros(len(points), dtype=bool)
    taken[RIM[5:12]] = True

    assert (seated(points, bed, taken) == points).all()
