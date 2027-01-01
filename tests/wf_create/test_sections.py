import numpy
import pytest
import surface_shapes as shapes

from wf_create.core.mirror import Plane
from wf_create.services.polylines import Line, reflected
from wf_create.services.sections import Cut, Divided, along_mirror
from wf_create.services.surface_topology import Surface

pytestmark = pytest.mark.blender

# A post from -2 to 2 along x, with a radius of one.
LONG = 4.0
MIDDLE = Plane(0, 0.0)
COUNT = 400


@pytest.fixture(scope="module")
def post() -> tuple[numpy.ndarray, numpy.ndarray]:
    upright = shapes.cylinder(around=61)
    return upright.points[:, [2, 0, 1]] - (LONG / 2, 0, 0), upright.triangles


def ring(along: float, lean: float = 0.0) -> Line:
    angle = numpy.linspace(0, 2 * numpy.pi, 80)
    across, up = numpy.cos(angle), numpy.sin(angle)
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


@pytest.mark.parametrize(("place", "expected"), [(0.004, True), (0.1, False)])
def test_along_mirror_is_a_cut_as_good_as_on_it(post, place, expected):
    assert along_mirror(Cut(ring(place)), MIDDLE, post[0]) is expected
    assert not along_mirror(Cut(ring(place)), None, post[0])


def test_a_cut_that_leaves_less_than_a_part_is_left_out(post):
    found = divided(post, Cut(ring(0.43)), Cut(ring(0.44)))

    assert len(found.sections) == 2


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
