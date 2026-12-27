import numpy
import pytest
from surface_shapes import block_with_hole, cube, cylinder, flat, tunnels, welded
from thin_tube import RADIUS, thin_tube

from wf_create.services.surface_seal import is_shredded, sealed, without_grooves
from wf_create.services.surface_topology import halves, triangle_tree

pytestmark = pytest.mark.blender

WALL = 0.2


def torn_wall():
    # A thin closed wall, 12 across, with a hole two units wide right through it.
    block = block_with_hole(2)
    return block.points * (1, 1, WALL), block.triangles


def blocked(points, triangles, place):
    # If something crosses the wall here.
    hit = triangle_tree(points, triangles).ray_cast((*place, 5.0), (0.0, 0.0, -1.0))
    return hit[0] is not None


def slotted_box(depth):
    # A box 2 wide with a slot 0.2 wide cut down from the top, `depth` deep.
    outline = [(-1, 0), (1, 0), (1, 1), (0.1, 1), (0.1, 1 - depth), (-0.1, 1 - depth), (-0.1, 1)]
    outline = numpy.array([*outline, (-1, 1)], dtype=float)
    fan = [(0, 1, 4), (0, 4, 5), (1, 2, 3), (1, 3, 4), (0, 5, 6), (0, 6, 7)]
    count = len(outline)
    front = numpy.column_stack((outline[:, 0], numpy.full(count, -1.0), outline[:, 1]))
    back = front * (1, -1, 1)
    points = numpy.concatenate((front, back))
    faces = fan + [(c + count, b + count, a + count) for a, b, c in fan]
    for one in range(count):
        other = (one + 1) % count
        faces += [(other, one, one + count), (other, one + count, other + count)]
    return welded(points, numpy.array(faces))


def test_is_shredded_only_with_more_tunnels_than_a_made_thing_has():
    ring = block_with_hole(2)
    many = numpy.concatenate([ring.triangles + len(ring.points) * copy for copy in range(101)])
    points = numpy.tile(ring.points, (101, 1))

    assert not is_shredded(ring.points, ring.triangles)
    assert not is_shredded(cube().points, cube().triangles)
    assert is_shredded(points, many)


def test_sealed_closes_a_tear_through_a_thin_wall(clean_scene):
    points, triangles = torn_wall()

    mended = sealed(points, triangles, 0.6, clean_scene)

    assert not blocked(points, triangles, (6.0, 6.0))
    assert blocked(*mended, (6.0, 6.0))
    assert (mended[0].max(axis=0) < (12.1, 12.1, WALL + 0.6)).all()


def test_sealed_leaves_a_hole_through_something_thick(clean_scene):
    block = block_with_hole(2)

    points, triangles = sealed(block.points * (1, 1, 4), block.triangles, 0.6, clean_scene)

    assert not blocked(points, triangles, (6.0, 6.0))
    assert tunnels(points, triangles) == 1


def test_sealed_closes_a_tear_many_quads_wide(clean_scene):
    points, triangles = torn_wall()

    mended = sealed(points, triangles, 0.2, clean_scene)

    assert blocked(*mended, (6.0, 6.0))


def test_sealed_leaves_a_low_cuff_open(clean_scene):
    # A ring of cloth no higher than a quad: what fills it is as thin as a plug in a tear.
    height, sides = 0.3, 48
    turn = numpy.linspace(0, 2 * numpy.pi, sides, endpoint=False)
    around = numpy.column_stack((numpy.cos(turn), numpy.sin(turn), numpy.zeros(sides)))
    corners = [(1.0, 0.0), (1.0, height), (0.9, height), (0.9, 0.0)]
    points = numpy.concatenate([around * wide + (0, 0, high) for wide, high in corners])
    one = numpy.arange(sides)
    other = numpy.roll(one, -1)
    rows = [(row * sides, (row + 1) % 4 * sides) for row in range(4)]
    quads = [
        numpy.stack((one + low, other + low, other + top, one + top), axis=1) for low, top in rows
    ]

    points, triangles = sealed(points, halves(numpy.concatenate(quads)), 0.3, clean_scene)

    assert not blocked(points, triangles, (0.0, 0.0))


def torn_ridge(slope):
    # A thin roof 12 across, with a hole over its ridge.
    points, triangles = flat(60, 60)
    points[:, :2] /= 5
    points[:, 2] = -slope * numpy.abs(points[:, 0] - 6)
    middles = points[triangles].mean(axis=1)
    hole = (numpy.abs(middles[:, 0] - 6) < 0.4) & (numpy.abs(middles[:, 1] - 6) < 1.2)
    triangles, count = triangles[~hole], len(points)
    sides = numpy.concatenate([triangles[:, [one, (one + 1) % 3]] for one in range(3)])
    back = (sides[:, ::-1] @ (count, 1)).tolist()
    first, second = sides[~numpy.isin(sides @ (count, 1), back)].T
    ends = [(second, first, first + count), (second, first + count, second + count)]
    walls = [numpy.stack(corners, axis=1) for corners in ends]
    return welded(
        numpy.concatenate((points, points - (0, 0, WALL))),
        numpy.concatenate((triangles, triangles[:, ::-1] + count, *walls)),
    )


def test_sealed_closes_a_hole_with_the_wall_all_around_it_though_it_bends(clean_scene):
    roof = torn_ridge(3)

    points, triangles = sealed(roof.points, roof.triangles, 0.6, clean_scene)

    top = triangle_tree(points, triangles).ray_cast((6.02, 6.03, 9.0), (0.0, 0.0, -1.0))[0]
    assert top.z > -0.6


def test_sealed_keeps_two_sleeves_apart(clean_scene):
    # The rims of two thin sleeves go the way of what would join them, but only for a bit.
    sleeve, quads = thin_tube(60, 20)
    aside = numpy.array((RADIUS + 0.1, 0, 0))
    points = numpy.concatenate((sleeve - aside, sleeve + aside))
    triangles = halves(numpy.concatenate((quads, quads + len(sleeve))))

    points, triangles = sealed(points, triangles, 0.2, clean_scene)

    assert not blocked(points, triangles, (0.0, 0.0))


@pytest.mark.parametrize("depth", [0.15, 0.8])
def test_without_grooves_fills_a_slot_no_quad_fits_in(clean_scene, depth):
    box = slotted_box(depth)

    points, triangles = without_grooves(box.points, box.triangles, 0.2, clean_scene)

    height = triangle_tree(points, triangles).ray_cast((0.0, 0.0, 5.0), (0.0, 0.0, -1.0))[0].z
    assert height == pytest.approx(1, abs=0.05)


def test_without_grooves_keeps_a_slot_a_quad_fits_in(clean_scene):
    box = slotted_box(0.8)

    points, triangles = without_grooves(box.points, box.triangles, 0.08, clean_scene)

    height = triangle_tree(points, triangles).ray_cast((0.0, 0.0, 5.0), (0.0, 0.0, -1.0))[0].z
    assert height == pytest.approx(0.2, abs=0.01)


def test_without_grooves_keeps_two_limbs_apart(clean_scene):
    # Two posts side by side with a gap narrower than a quad, open on both sides.
    post = cube()
    slim, aside = post.points * (0.4, 0.4, 1), numpy.array((0.46, 0, 0))
    points = numpy.concatenate((slim - aside, slim + aside))
    triangles = numpy.concatenate((post.triangles, post.triangles + len(post.points)))

    points, triangles = without_grooves(points, triangles, 0.2, clean_scene)

    tree = triangle_tree(points, triangles)
    for height in (-0.5, 0.0, 0.5):
        assert tree.ray_cast((0.0, -3.0, height), (0.0, 1.0, 0.0))[0] is None


def test_without_grooves_returns_a_plain_shape_as_it_came(clean_scene):
    pipe = cylinder()

    points, triangles = without_grooves(pipe.points, pipe.triangles, 0.2, clean_scene)

    assert points is pipe.points
    assert triangles is pipe.triangles
