import numpy
from reflow_blocks import two_sheets, with_one_through

from wf_create.services.surface_crossing import crossing_quads, knot_sizes


def test_knot_sizes_of_quads_that_cross_nothing_are_zero():
    mesh = two_sheets(0.5)

    assert not knot_sizes(mesh.points, mesh.quads).any()


def test_knot_sizes_count_the_quads_of_every_knot_on_its_own():
    mesh = two_sheets(0.5)
    points = with_one_through(mesh)
    crossing = {quad for pair in crossing_quads(points, mesh.quads) for quad in pair}
    away = numpy.array([100.0, 0, 0])
    # A second copy with nothing wrong, and a third with the same knot.
    points = numpy.concatenate((points, mesh.points + away, points + 2 * away))
    vertices = len(mesh.points)
    quads = numpy.concatenate([mesh.quads + copy * vertices for copy in range(3)])

    sizes = knot_sizes(points, quads).reshape(3, -1)

    assert set(numpy.flatnonzero(sizes[0])) == crossing
    assert set(sizes[0][sizes[0] > 0]) == {len(crossing)}
    assert not sizes[1].any()
    assert (sizes[2] == sizes[0]).all()
