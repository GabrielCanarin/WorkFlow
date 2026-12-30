import numpy
import pytest
from reflow_tubes import RADIUS, ROWS, bottle, mirrored, moved, open_tube, shape_of, together

from wf_create.reflow.limbs.skin import Skin
from wf_create.reflow.quad_mesh import QuadMesh

pytestmark = pytest.mark.blender


def test_laid_takes_the_wall_that_faces_the_same_way():
    # Two walls a third of a quad apart, back to back, and a place nearer to the wrong one.
    thick = 0.3
    inner = QuadMesh(
        open_tube().points * [1 - thick / RADIUS, 1 - thick / RADIUS, 1], open_tube().quads[:, ::-1]
    )
    skin = Skin(shape_of(together(open_tube(), inner)))
    place = numpy.array([[RADIUS - 0.8 * thick, 0, 5.0]])

    outwards = skin.laid(place, numpy.array([[1.0, 0, 0]]))
    inwards = skin.laid(place, numpy.array([[-1.0, 0, 0]]))

    assert outwards[0, 0] == pytest.approx(RADIUS, abs=0.03)
    assert inwards[0, 0] == pytest.approx(RADIUS - thick, abs=0.03)


def test_laid_leaves_a_place_with_no_wall_of_its_side_where_it_is():
    place = numpy.array([[RADIUS, 0, 5.0]])

    laid = Skin(shape_of(open_tube())).laid(place, numpy.array([[-1.0, 0, 0]]))

    assert laid.tolist() == place.tolist()


def test_evened_spreads_the_moving_points_along_the_surface():
    tube = open_tube()
    middle = numpy.flatnonzero(tube.points[:, 2] == ROWS // 2)
    pushed = tube.points.copy()
    pushed[middle, 2] += 0.4

    evened = Skin(shape_of(tube)).evened(QuadMesh(pushed, tube.quads), middle)

    assert evened.points[middle, 2] == pytest.approx(ROWS // 2, abs=0.02)
    still = numpy.delete(numpy.arange(len(pushed)), middle)
    assert (evened.points[still] == pushed[still]).all()


def test_seen_is_less_where_another_wall_stands_close():
    # The two bottles nearly touch in their thick parts.
    one = moved(bottle(), (3 * RADIUS + 0.5, 0, 0))
    skin = Skin(shape_of(together(one, mirrored(one))))
    places = numpy.array([[0.5, 0, -6.0], [6 * RADIUS + 0.5, 0, -6.0]])
    facing = numpy.array([[-1.0, 0, 0], [1.0, 0, 0]])

    between, outside = skin.seen(places, facing, 100)

    assert outside == pytest.approx(1)
    assert between < 0.5


@pytest.mark.parametrize(("aside", "even"), [(0, 1), (30, 0)])
def test_evenness_is_the_share_that_lies_across_from_the_shape(aside, even):
    skin = Skin(shape_of(moved(bottle(), (aside, 0, 0))))

    assert skin.evenness() == pytest.approx(even)
