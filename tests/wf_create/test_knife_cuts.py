import numpy
import pytest
import surface_shapes as shapes
from reflow_blocks import block_of, cells

from wf_create.services.knife import Stroke, View, cuts_of
from wf_create.services.polylines import Line, tangents
from wf_create.services.surface_topology import Surface, halves

pytestmark = pytest.mark.blender

# From the front, with z up: two units of the scene are 1000 pixels, and the middle is at 500, 500.
FRONT = View(
    numpy.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 0.1, 0, 0], [0, 0, 0, 1.0]]), (1000, 1000)
)


def cut(surface: Surface, places: list[tuple[float, float]], *, closed: bool = False, view=FRONT):
    # The cuts through the walls of every thing in a list of their own.
    return cuts_of(surface.points, surface.triangles, view, Stroke(places, closed))


def post(at: float = 0.0, radius: float = 0.2) -> Surface:
    surface = shapes.cylinder(height=1.6)
    return surface.moved(surface.points * (radius, radius, 1) + (at, 0, -0.8))


def both(first: Surface, second: Surface) -> Surface:
    return Surface.of(
        numpy.concatenate((first.points, second.points)),
        numpy.concatenate((first.triangles, second.triangles + len(first.points))),
    )


def test_a_stroke_across_goes_right_through():
    ((ring,),) = cut(post(), [(200, 500), (800, 500)])

    assert ring.closed
    assert ring.points[:, 2] == pytest.approx(0, abs=1e-6)
    assert ring.length == pytest.approx(2 * numpy.pi * 0.2, rel=0.01)


def test_a_slanted_stroke_makes_a_slanted_cut():
    ((ring,),) = cut(post(), [(200, 350), (800, 650)])

    assert ring.points[:, 2] == pytest.approx(ring.points[:, 0] / 2, abs=1e-6)


def test_a_stroke_that_stops_inside_goes_on_to_both_edges():
    ((ring,),) = cut(post(), [(450, 500), (560, 500)])

    assert ring.length == pytest.approx(2 * numpy.pi * 0.2, rel=0.01)


def test_only_what_the_stroke_passes_over_is_cut():
    posts = both(post(-0.5), post(0.5))

    ((ring,),) = cut(posts, [(100, 500), (450, 500)])

    assert ring.points[:, 0].max() < 0
    assert len(cut(posts, [(100, 500), (900, 500)])) == 2


def test_what_is_hidden_behind_is_not_cut():
    hidden = post(radius=0.1)
    both_posts = both(post(), hidden.moved(numpy.add(hidden.points, (0, 0.6, 0))))

    ((ring,),) = cut(both_posts, [(200, 500), (800, 500)])

    assert ring.points[:, 1].max() < 0.25


def test_a_closed_stroke_cuts_only_the_side_that_is_seen():
    block = shapes.cube()
    size = float(numpy.ptp(block.points, axis=0).max())
    block = block.moved(block.points / size)

    ((ring,),) = cut(block, [(400, 400), (600, 400), (600, 600), (400, 600)], closed=True)

    assert ring.closed
    assert ring.length == pytest.approx(4 * 0.4, rel=0.01)
    assert numpy.ptp(ring.points[:, 1]) == pytest.approx(0, abs=1e-6)


def test_a_small_ring_on_a_large_triangle_is_cut():
    points = numpy.array([[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1.0]])
    sheet = Surface.of(points, numpy.array([[0, 1, 2], [0, 2, 3]]))

    ((ring,),) = cut(sheet, [(600, 420), (680, 420), (680, 500), (600, 500)], closed=True)

    assert ring.closed
    assert ring.length == pytest.approx(4 * 0.16, rel=0.05)


def test_a_cut_of_an_open_sheet_goes_from_edge_to_edge():
    points, triangles = shapes.flat(20, 20)
    points = points - points.mean(axis=0)
    points = points / numpy.ptp(points, axis=0).max()
    sheet = Surface.of(points[:, [0, 2, 1]], triangles)

    ((line,),) = cut(sheet, [(100, 480), (900, 520)])

    assert not line.closed
    assert line.length == pytest.approx(1, rel=0.02)


def test_a_cut_seen_close_by_is_straight_from_the_eye():
    # An eye two units in front of the middle.
    close = View(
        numpy.array([[2, 0, 0, 0], [0, 0, 2, 0], [0, 1.1, 0, 1.9], [0, 1, 0, 2.0]]), (1000, 1000)
    )

    ((ring,),) = cut(post(), [(200, 650), (800, 650)], view=close)

    assert ring.points[:, 2] == pytest.approx(0.15 * (ring.points[:, 1] + 2), abs=1e-6)


def test_nothing_is_cut_beside_the_mesh():
    assert cut(post(), [(800, 500), (900, 500)]) == []


def cup(wall: float = 0.05) -> Surface:
    # Closed below, open above.
    steps = numpy.linspace(-0.6, 0.6, 24)
    outer = [(0.2, at) for at in steps]
    inner = [(0.2 - wall, at) for at in steps[::-1] if at > wall - 0.6]
    return turned([(0.01, -0.6), *outer, *inner, (0.01, wall - 0.6)])


def turned(rows: list[tuple[float, float]], around: int = 48) -> Surface:
    # Rows of a radius and a height, all the way round.
    angle = numpy.arange(around) / around * 2 * numpy.pi
    radius, height = numpy.array(rows, dtype=float).T[:, :, None]
    points = numpy.stack(
        numpy.broadcast_arrays(radius * numpy.cos(angle), radius * numpy.sin(angle), height), axis=2
    )
    here = numpy.arange((len(rows) - 1) * around)
    after = here - here % around + (here + 1) % around
    quads = numpy.stack((here, after, after + around, here + around), axis=1)
    return Surface.of(points.reshape(-1, 3), halves(quads))


def sleeve(wall: float = 0.05) -> Surface:
    # Open at both ends, with an inside and an outside.
    steps = numpy.linspace(-0.6, 0.6, 24)
    outer = [(0.2, at) for at in steps]
    return turned([*outer, *((0.2 - wall, at) for at in steps[::-1]), outer[0]])


@pytest.mark.parametrize("wall", [0.01, 0.05])
def test_a_stroke_across_something_hollow_cuts_its_inside_as_well(wall):
    ((outer, inner),) = cut(cup(wall), [(200, 500), (800, 500)])

    assert outer.length == pytest.approx(2 * numpy.pi * 0.2, rel=0.01)
    assert inner.length == pytest.approx(2 * numpy.pi * (0.2 - wall), rel=0.01)


@pytest.mark.parametrize("surface", [post(), sleeve()])
def test_a_stroke_along_a_tube_cuts_the_wall_behind_as_well(surface):
    ((front, behind),) = cut(surface, [(500, 950), (500, 50)])

    assert front.points[:, 1].max() < 0 < behind.points[:, 1].min()


def test_what_is_behind_a_wall_that_comes_apart_is_not_cut():
    sheet = shapes.flat(20, 20)
    points = sheet[0] / 20 - (0.5, 0.5, 0)
    front = Surface.of(points[:, [0, 2, 1]] - (0, 0.5, 0), sheet[1])

    ((line,),) = cut(both(front, post()), [(200, 500), (800, 500)])

    assert line.points[:, 1].max() < -0.4


@pytest.mark.parametrize(("size", "cuts"), [(0.03, 2), (0.12, 3)])
def test_something_small_and_loose_inside_stays_whole(size, cuts):
    # An eye in a head, or an arm in a sleeve.
    steps = numpy.linspace(0.05, numpy.pi - 0.05, 20)
    ball = turned([(size * numpy.sin(at), -size * numpy.cos(at)) for at in steps])

    (walls,) = cut(both(cup(), ball), [(200, 500), (800, 500)])

    assert len(walls) == cuts


def test_a_narrow_bore_is_cut_as_well():
    ((outer, inner),) = cut(cup(wall=0.17), [(200, 500), (800, 500)])

    assert inner.length < 0.2 * outer.length


def test_a_handle_that_hides_nothing_is_cut_alone():
    # A ring seen from its side: the stroke goes over one end of it.
    ring = shapes.ring()
    size = float(numpy.ptp(ring.points[:, 0]))
    upright = ring.moved(ring.points[:, [0, 2, 1]] / size)

    ((line,),) = cut(upright, [(520, 500), (800, 500)])

    assert line.points[:, 0].min() > 0


def frame(*legs: tuple[int, int]) -> Surface:
    # A panel as wide as 12, and legs that hold its ends together as well: each from where to where
    # across. Twelve are as high as 400 pixels.
    left, right = min(0, *(leg[0] for leg in legs)), max(12, *(leg[1] for leg in legs))
    filled = cells((0, 12), (0, 2), (0, 12))
    for end in ((0, 2), (10, 12)):
        filled |= cells((left, right), (0, 6), end)
    for leg in legs:
        filled |= cells(leg, (4, 6), (0, 12))
    mesh = block_of(filled)
    return Surface.of((mesh.points - (6, 0, 6)) / 15, halves(mesh.quads))


def test_all_that_holds_the_sides_together_is_cut():
    ((panel, *legs),) = cut(frame((1, 3), (9, 11)), [(280, 500), (720, 500)])

    assert panel.length == pytest.approx(28 / 15, rel=0.01)
    assert [leg.length for leg in legs] == pytest.approx([8 / 15, 8 / 15], rel=0.01)


@pytest.mark.parametrize(("wide", "cuts"), [(1, 2), (8, 1)])
def test_only_something_small_beside_the_stroke_is_cut_with_the_rest(wide, cuts):
    # The stroke ends before the leg. A wide one is not what the user wants to cut.
    (walls,) = cut(frame((15, 15 + wide)), [(280, 500), (720, 500)])

    assert len(walls) == cuts


@pytest.mark.parametrize(("size", "things"), [(0.01, 1), (0.05, 2)])
def test_something_small_that_the_stroke_passes_over_as_well_stays_whole(size, things):
    # The end of a lace in front of a boot, or a strap.
    lace = post(radius=size)
    hanging = lace.moved(lace.points * (1, 1, 0.5) + (0, -0.2 - 2 * size, 0.38))

    found = cut(both(post(), hanging), [(200, 500), (800, 500)])

    assert len(found) == things


def test_an_outline_around_the_end_of_something_hollow_cuts_its_inside_as_well():
    ((outer, inner),) = cut(cup(), [(300, 500), (700, 500), (700, 900), (300, 900)], closed=True)

    assert outer.length > inner.length


def on_the_left(ring: Line, surface: Surface) -> numpy.ndarray:
    # How far from each place of it to its left.
    points = ring.points[:-1]
    facing = surface.tree().nearest(points)[1]
    return numpy.cross(facing, tangents(ring)[:-1])


@pytest.mark.parametrize("turned_round", [True, False])
def test_an_outline_has_its_inside_on_the_left(turned_round):
    places = [(400, 400), (600, 400), (600, 600), (400, 600)]
    surface = post(radius=0.9)

    ((ring,),) = cut(surface, places[::-1] if turned_round else places, closed=True)

    inwards = ring.points.mean(axis=0) - ring.points[:-1]
    assert (on_the_left(ring, surface) * inwards).sum(axis=1).mean() > 0
