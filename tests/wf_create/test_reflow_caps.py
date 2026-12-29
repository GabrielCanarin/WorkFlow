import numpy
import pytest
from quad_doubles import needs_engine
from reflow_posts import QUAD, is_sound, part_of, tube_of_net

from wf_create.reflow.quad_mesh import QuadMesh, edges_of
from wf_create.reflow.tubes.caps import with_calm_caps
from wf_create.reflow.tubes.ring_net import ring_net
from wf_create.services.polylines import Line, point_tree

pytestmark = [pytest.mark.blender, needs_engine]

# In quads: how far each ring of a wall and of the flat cap on it is from the axis, and how high.
RADII = numpy.array([*[8.0] * 12, *numpy.linspace(8, 2, 11)[1:]])
HEIGHTS = numpy.array([*range(12), *[11] * 10])


def capped(columns: int, fine: int = 1) -> QuadMesh:
    rings = numpy.arange((len(RADII) - 1) * fine + 1) / fine
    heights, radii = (
        numpy.interp(rings, range(len(each)), each) * QUAD for each in (HEIGHTS, RADII)
    )
    return tube_of_net(ring_net(columns, len(rings) - 1, []), heights, radii)


def widths(mesh: QuadMesh) -> numpy.ndarray:
    # The shortest side of each quad of the cap, in quads.
    corners = mesh.points[mesh.quads]
    on_cap = numpy.isclose(corners[..., 2], 11 * QUAD).all(axis=1)
    sides = numpy.linalg.norm(corners - numpy.roll(corners, -1, axis=1), axis=2) / QUAD
    return sides[on_cap].min(axis=1)


def has_row_at(mesh: QuadMesh, radius: float) -> bool:
    # Whether edges go all round the cap there.
    away = numpy.linalg.norm(mesh.points[:, :2], axis=1)
    there = numpy.isclose(away, radius, atol=0.05 * QUAD) & (mesh.points[:, 2] > 10 * QUAD)
    along = there[edges_of(mesh.quads)].all(axis=1).sum()
    return 0 < along == there.sum()


def test_with_calm_caps_ends_columns_on_the_way_to_the_middle():
    mesh = capped(48)

    after = with_calm_caps(part_of(capped(96, 2)), mesh)

    assert is_sound(after)
    assert len(after.quads) < len(mesh.quads)
    assert (widths(mesh) < 0.5).sum() > 300
    assert (widths(after) < 0.5).sum() == 0


def test_with_calm_caps_keeps_the_wall():
    mesh = capped(48)

    after = with_calm_caps(part_of(capped(96, 2)), mesh)

    low = mesh.points[mesh.points[:, 2] < 5 * QUAD]
    _, away = point_tree(after.points).nearest(low)
    assert away.max() < 0.001 * QUAD


def test_with_calm_caps_leaves_a_cap_that_is_calm():
    # As many columns as a ring half way in has room for.
    mesh = capped(20)

    assert with_calm_caps(part_of(capped(80, 2)), mesh) is mesh


def test_with_calm_caps_keeps_a_row_whole_on_a_line_of_the_shape():
    radius, turns = RADII[15] * QUAD, numpy.linspace(0, 2 * numpy.pi, 97)
    circle = numpy.stack((radius * numpy.cos(turns), radius * numpy.sin(turns)), axis=1)
    line = Line(numpy.pad(circle, ((0, 0), (0, 1)), constant_values=11 * QUAD), closed=True)
    shape, mesh = capped(96, 2), capped(48)

    after = with_calm_caps(part_of(shape, line), mesh)

    assert len(after.quads) < len(mesh.quads)
    assert has_row_at(after, radius)
    assert not has_row_at(with_calm_caps(part_of(shape), mesh), radius)
