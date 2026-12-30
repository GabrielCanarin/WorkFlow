from dataclasses import replace

import numpy
import pytest
from quad_doubles import needs_engine
from reflow_posts import QUAD, TOP, part_of, post

from wf_create.reflow.tubes.profiles import TURNS, Profile, turned_bodies

pytestmark = [pytest.mark.blender, needs_engine]


@pytest.fixture(scope="module")
def body():
    return turned_bodies(part_of(post(4)))[0]


def on_wall(body: Profile) -> numpy.ndarray:
    height = body.points[:, 1] + body.axis.place[2]
    return (height > 1 + QUAD) & (height < TOP - QUAD)


def test_turned_bodies_finds_the_axis_of_a_post(body):
    axis = body.axis

    assert numpy.abs(axis.way) == pytest.approx([0, 0, 1], abs=1e-3)
    assert axis.place[:2] == pytest.approx([0, 0], abs=1e-2)


def test_turned_bodies_reads_the_wall_of_a_post(body):
    wall = on_wall(body)

    assert body.points[wall, 0] == pytest.approx(1, abs=0.01)
    assert numpy.ptp(body.points[wall, 1]) == pytest.approx(TOP - 1, abs=3 * QUAD)
    assert body.there[wall].all()
    assert numpy.abs(body.middles).max() < 0.05 * QUAD


def test_turned_bodies_sees_where_a_peg_stands_on_the_post():
    body = turned_bodies(part_of(post(4, peg=True)))[0]

    gone = on_wall(body) & ~body.there.all(axis=1)
    assert gone.sum() * body.step == pytest.approx(4 * QUAD, abs=QUAD)
    assert body.there[gone].mean(axis=1).min() > 0.8


def test_turned_bodies_ends_where_walls_run_against_each_other():
    # A second skin that looks inwards: at its edges three walls and more meet.
    part = part_of(post(4))
    height = part.points[part.triangles].mean(axis=1)[:, 2]
    inwards = part.triangles[(height > 3) & (height < 4)][:, ::-1]

    bodies = turned_bodies(replace(part, triangles=numpy.concatenate((part.triangles, inwards))))

    assert numpy.abs(bodies[0].axis.way) == pytest.approx([0, 0, 1], abs=1e-3)


def test_placed_tells_the_place_and_the_turn_of_points(body):
    turns, axis = TURNS[::6], body.axis
    rows = numpy.flatnonzero(on_wall(body))[::9]
    ways = numpy.cos(turns)[:, None] * axis.first + numpy.sin(turns)[:, None] * axis.second
    turned = numpy.tile(turns, len(rows))
    out = numpy.tile(ways, (len(rows), 1))
    points = axis.place + out + numpy.repeat(body.points[rows, 1], len(turns))[:, None] * axis.way

    placed = body.placed(points, out, QUAD)

    assert placed.places == pytest.approx(numpy.repeat(rows, len(turns)), abs=1)
    assert numpy.cos(placed.turns - turned) == pytest.approx(1, abs=1e-4)


def test_placed_leaves_out_what_faces_the_other_way(body):
    axis = body.axis
    height = body.points[len(body) // 2, 1]
    point = (axis.place + axis.first + height * axis.way)[None]

    placed = body.placed(point, -axis.first[None], QUAD)

    assert placed.places.tolist() == [-1]
    assert numpy.isinf(placed.distances).all()
