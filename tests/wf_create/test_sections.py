import numpy
import pytest
import surface_shapes as shapes

from wf_create.core.mirror import Plane
from wf_create.services.cut_sides import Cut, along_mirror
from wf_create.services.polylines import Line, reflected
from wf_create.services.sections import Divided
from wf_create.services.surface_gaps import border_loops
from wf_create.services.surface_topology import Surface, half_edges

pytestmark = pytest.mark.blender

# A post from -2 to 2 along x, with a radius of one.
LONG = 4.0
MIDDLE = Plane(0, 0.0)
COUNT = 400


@pytest.fixture(scope="module")
def post() -> tuple[numpy.ndarray, numpy.ndarray]:
    upright = shapes.cylinder(around=61)
    return upright.points[:, [2, 0, 1]] - (LONG / 2, 0, 0), upright.triangles


def ring(along: float, lean: float = 0.0, radius: float = 1.0) -> Line:
    angle = numpy.linspace(0, 2 * numpy.pi, 80)
    across, up = radius * numpy.cos(angle), radius * numpy.sin(angle)
    points = numpy.stack((along + lean * up, across, up), axis=1)
    points[-1] = points[0]
    return Line(points, True)


def divided(post, *cuts: Cut, mirror: Plane | None = None, count: int = COUNT) -> Divided:
    return Divided.of(*post, cuts, mirror, count)


def area(points: numpy.ndarray, triangles: numpy.ndarray) -> float:
    return float(Surface.of(points, triangles).areas.sum())


def test_divided_by_a_ring_has_two_sections_and_a_seam_between_them(post):
    found = divided(post, Cut(ring(0.43)))

    assert len(found.sections) == 2
    assert sum(area(each.points, each.triangles) for each in found.sections) == pytest.approx(
        area(*post)
    )
    (seam,) = found.seams
    assert sorted(seam.parts) == [0, 1]
    assert seam.line.closed
    assert seam.line.points[:, 0] == pytest.approx(0.43, abs=1e-3)


def test_divided_by_a_cut_beside_the_mesh_is_nothing(post):
    assert divided(post, Cut(ring(9.0))) is None


def test_divided_with_a_mirror_is_cut_on_both_sides(post):
    found = divided(post, Cut(ring(1.03)), mirror=MIDDLE)

    images = [each.image_of for each in found.sections]
    over = [each.mirror for each in found.sections]
    assert len(found.sections) == 3
    assert over.count(MIDDLE) == 1
    assert images.count(None) == 2
    (seam,) = found.seams
    assert seam.line.points[:, 0].mean() > 0
    assert not found.together


def test_divided_by_a_cut_on_one_side_alone_puts_the_other_side_together_again(post):
    found = divided(post, Cut(ring(1.03), alone=True), mirror=MIDDLE)

    (pair,) = found.together
    assert found.sections[pair[0]].points[:, 0].min() < -1
    assert sorted(numpy.bincount(found.shades())) == [1, 2]


def test_divided_by_both_sides_drawn_alone_keeps_both_cuts(post):
    cuts = Cut(ring(1.03), alone=True), Cut(ring(-1.05), alone=True)

    found = divided(post, *cuts, mirror=MIDDLE)

    assert len(found.sections) == 3
    assert not found.together


def test_shades_of_a_part_and_its_image_are_the_same(post):
    found = divided(post, Cut(ring(1.03)), mirror=MIDDLE)

    shades = found.shades()

    middle = next(at for at, each in enumerate(found.sections) if each.mirror is not None)
    assert shades[middle] == 0
    assert sorted(shades.tolist()) == [0, 1, 1]


def test_shades_of_the_halves_of_a_cut_along_the_mirror_are_two(post):
    found = divided(post, Cut(ring(0.004)), mirror=MIDDLE)

    assert sorted(found.shades().tolist()) == [0, 1]
    assert found.seams[0].line.points[:, 0] == pytest.approx(0, abs=0.003)


@pytest.mark.parametrize("outline_first", [True, False])
def test_what_an_outline_keeps_whole_is_not_parted_by_an_earlier_cut_along_the_mirror(
    post, outline_first
):
    angle = numpy.linspace(2 * numpy.pi, 0, 60)
    up = 0.4 * numpy.sin(angle)
    places = numpy.stack((0.4 * numpy.cos(angle), numpy.sqrt(1 - up**2), up), axis=1)
    outline, along = Cut(Line(places, True), around=True), Cut(ring(0.0))
    found = divided(post, outline, mirror=MIDDLE, count=4000)

    cuts = (outline, along) if outline_first else (along, outline)
    halves = found.halves_in(divided(post, *cuts, mirror=MIDDLE, count=4000), MIDDLE)

    inside = min(range(2), key=lambda at: numpy.ptp(found.sections[at].points[:, 0]))
    assert halves[inside] is outline_first
    assert halves[1 - inside]


@pytest.mark.parametrize(("place", "expected"), [(0.004, True), (0.1, False)])
def test_along_mirror_is_a_cut_as_good_as_on_it(post, place, expected):
    assert along_mirror(Cut(ring(place)), MIDDLE, post[0]) is expected
    assert not along_mirror(Cut(ring(place)), None, post[0])


def test_a_cut_that_leaves_less_than_a_part_is_left_out(post):
    found = divided(post, Cut(ring(0.43)), Cut(ring(0.44)))

    assert len(found.sections) == 2


@pytest.mark.parametrize("mirror", [None, MIDDLE])
def test_a_speck_cut_out_along_with_the_rest_is_left_out_alone(post, mirror):
    # One of the walls that a stroke goes through is a bump that only just reaches over it.
    angle = numpy.linspace(0, 2 * numpy.pi, 40)
    places = numpy.stack((0.6 + 0.05 * numpy.cos(angle), 0.05 * numpy.sin(angle), angle * 0 + 1))
    speck = Line(places.T, True)

    found = divided(post, Cut(ring(0.43)), Cut(speck, behind=True), mirror=mirror)

    assert len(found.sections) == (2 if mirror is None else 3)
    assert all(seam.line.length > 5 for seam in found.seams)


def test_a_loose_piece_goes_with_the_section_it_is_closest_to(post):
    points, triangles = post
    button = shapes.cube(4)
    pieces = points, button.points * 0.1 + (1.5, 0, 1.2)
    faces = triangles, button.triangles + len(points)
    both = numpy.concatenate(pieces), numpy.concatenate(faces)

    found = Divided.of(*both, [Cut(ring(0.43))], None, COUNT)

    highest = [each.points[:, 2].max() for each in found.sections]
    assert len(found.sections) == 2
    with_button = found.sections[int(numpy.argmax(highest))]
    assert min(highest) < 1.05 < max(highest)
    assert with_button.points[:, 0].min() > 0.4


def test_a_seam_over_the_mirror_is_alike_on_both_sides_of_it():
    # The ends of the cut are where the surface ends, which is not quite the same on both sides.
    points, triangles = shapes.flat(20, 20)
    points = points - (10, 0, 0)
    points[:, 0] += numpy.where(points[:, 0] < -9.5, 0.03, 0)
    line = Line(numpy.stack((numpy.linspace(-12, 12, 60), *numpy.full((2, 60), 7.3)), axis=1))
    line.points[:, 2] = 0

    found = Divided.of(points, triangles, [Cut(line)], MIDDLE, COUNT)

    (seam,) = found.seams
    image = reflected(seam.line.points, MIDDLE)
    assert seam.line.points == pytest.approx(image[::-1], abs=1e-9)


def test_whole_is_one_section_with_no_seam(post):
    found = Divided.whole(*post, MIDDLE)

    (section,) = found.sections
    assert section.mirror == MIDDLE
    assert not found.seams
    assert not found.together


def torus_cut(*turns: float) -> tuple[Surface, list[Line]]:
    torus = shapes.ring()
    middle = numpy.linalg.norm(torus.points[:, :2], axis=1)
    large, small = (middle.max() + middle.min()) / 2, (middle.max() - middle.min()) / 2
    lines = []
    for turn in turns:
        points = ring(0, radius=small).points[:, [1, 0, 2]] + (large, 0, 0)
        cosine, sine = numpy.cos(turn), numpy.sin(turn)
        lines.append(Line(points @ [[cosine, sine, 0], [-sine, cosine, 0], [0, 0, 1]], True))
    return torus, lines


def test_a_cut_that_divides_nothing_is_left_out():
    torus, (one, other) = torus_cut(0, 1)

    assert Divided.of(torus.points, torus.triangles, [Cut(one)], None, COUNT) is None
    both = Divided.of(torus.points, torus.triangles, [Cut(one), Cut(other)], None, COUNT)
    assert len(both.sections) == 2


def test_a_cut_too_short_for_quads_is_closed_and_still_divides():
    # A ring that is as thin as a strand on one side.
    torus, (thick,) = torus_cut(0)
    points, center = torus.points, thick.points[:-1].mean(axis=0)
    flat = points * (1, 1, 0)
    middle = flat / numpy.linalg.norm(flat, axis=1)[:, None] * center[0]
    turned = numpy.abs(numpy.arctan2(points[:, 1], points[:, 0]))
    points = middle + (points - middle) * numpy.interp(turned, (0, numpy.pi), (1, 0.02))[:, None]
    strand = Line(((thick.points - center) * 0.02 + center) * (-1, 1, 1), True)
    cuts = [Cut(thick), Cut(strand, behind=True)]
    # Far from both, a triangle that faces the wrong way, as in generated meshes.
    triangles = torus.triangles.copy()
    wrong = int(points[triangles].mean(axis=1)[:, 1].argmax())
    triangles[wrong] = triangles[wrong][::-1]

    found = Divided.of(points, triangles, cuts, None, COUNT)

    (seam,) = found.seams
    assert len(found.sections) == 2
    assert seam.line.length == pytest.approx(thick.length, rel=0.05)
    for section in found.sections:
        edges, uses = numpy.unique(
            numpy.sort(half_edges(section.triangles), axis=1), axis=0, return_counts=True
        )
        assert section.points[edges[uses == 1]][..., 0].min() > 0


def test_a_small_hole_of_a_section_is_closed_also_where_another_faces_the_wrong_way(post):
    points, triangles = post
    along = points[triangles].mean(axis=1)[:, 0]
    triangles = triangles.copy()
    wrong, missing = int(numpy.abs(along - 1).argmin()), int(numpy.abs(along + 1).argmin())
    triangles[wrong] = triangles[wrong][::-1]
    torn = points, numpy.delete(triangles, missing, axis=0)

    found = divided(torn, Cut(ring(0.43)))

    assert found.sections[0].points[:, 0].max() < 0.5
    openings = len(border_loops(found.sections[0].triangles))
    assert openings == len(border_loops(divided(post, Cut(ring(0.43))).sections[0].triangles))


def test_a_cut_that_divides_nothing_leaves_the_others_as_they_are(post):
    torus, (idle,) = torus_cut(0)
    points, triangles = post
    size = len(points)
    both = (
        numpy.concatenate((points, numpy.add(torus.points, (0, 0, 20)))),
        numpy.concatenate((triangles, torus.triangles + size)),
    )
    idle = Line(numpy.add(idle.points, (0, 0, 20)), True)

    found = Divided.of(*both, [Cut(idle), Cut(ring(0.43))], None, COUNT)

    (seam,) = found.seams
    assert seam.line.points[:, 0] == pytest.approx(0.43, abs=1e-3)
    assert len(found.sections) == 2


def test_the_same_cut_drawn_alone_and_then_with_the_mirror_is_on_both_sides(post):
    found = divided(post, Cut(ring(1.03), alone=True), Cut(ring(1.032)), mirror=MIDDLE)

    assert len(found.sections) == 3
    assert not found.together


def test_a_belt_of_one_cut_alone_and_one_on_both_sides_keeps_both(post):
    found = divided(post, Cut(ring(1.0), alone=True), Cut(ring(1.4)), mirror=MIDDLE)

    assert len(found.sections) == 5
    assert len(found.together) == 1


def test_a_cut_that_leaves_less_than_a_part_goes_with_its_image(post):
    cuts = Cut(ring(1.03)), Cut(ring(1.04)), Cut(ring(-1.5), alone=True)

    found = divided(post, *cuts, mirror=MIDDLE)

    assert len(found.sections) == 5
    assert len(found.seams) == 2


@pytest.fixture(scope="module")
def cup() -> tuple[numpy.ndarray, numpy.ndarray]:
    # Along x: closed at -2, open at 2, with a wall 0.3 thick.
    around, heights = 48, 40
    angle = numpy.arange(around) / around * 2 * numpy.pi
    outer = [(1.0, at) for at in numpy.linspace(-2, 2, heights)]
    inner = [(0.7, at) for at in numpy.linspace(2, -1.7, heights)]
    rows = [(0.02, -2.0), (0.5, -2.0), *outer, *inner, (0.35, -1.7), (0.02, -1.7)]
    radius, along = numpy.array(rows).T[:, :, None]
    points = numpy.stack(
        numpy.broadcast_arrays(along, radius * numpy.cos(angle), radius * numpy.sin(angle)), axis=2
    ).reshape(-1, 3)
    here = numpy.arange((len(rows) - 1) * around)
    after = here - here % around + (here + 1) % around
    quads = numpy.stack((here, after, after + around, here + around), axis=1)
    return points, numpy.concatenate((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))


def test_the_walls_of_something_hollow_are_one_part(cup):
    cuts = [Cut(ring(0.4)), Cut(ring(0.4, radius=0.7), behind=True)]

    found = Divided.of(*cup, cuts, None, COUNT)

    assert len(found.sections) == 3
    shades = found.shades()
    ends = [each.points[:, 0].max() > 1 for each in found.sections]
    assert sorted(zip(ends, shades.tolist(), strict=True)) == [(False, 0), (False, 0), (True, 1)]
    (pair,) = found.walls
    assert not any(ends[section] for section in pair)


def test_the_walls_of_both_sides_of_a_mirror_have_one_shade(cup):
    points, triangles = cup
    size = len(points)
    two = (
        numpy.concatenate((numpy.add(points, (4, 0, 0)), points * (-1, 1, 1) - (4, 0, 0))),
        numpy.concatenate((triangles, triangles[:, ::-1] + size)),
    )
    cuts = [Cut(ring(4.4)), Cut(ring(4.4, radius=0.7), behind=True)]

    found = Divided.of(*two, cuts, MIDDLE, COUNT)

    assert sorted(numpy.bincount(found.shades()).tolist()) == [2, 4]
