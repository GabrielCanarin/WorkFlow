import numpy
import pytest
from thin_tube import rim_at, thin_tube

from wf_create.services.polylines import Line
from wf_create.services.surface_chains import lay_lines
from wf_create.services.surface_topology import Surface

pytestmark = pytest.mark.blender

AROUND, ALONG = 120, 40


def test_lay_lines_holds_the_whole_rim_of_a_thin_wall():
    # The line dips into the wall, and the triangles pulled over its end face the other way.
    points, quads = thin_tube(AROUND, ALONG)
    triangles = numpy.concatenate((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))
    dipping = rim_at(2.0).points
    dipping[:, 2] -= 0.015 * (1 + numpy.sin(numpy.linspace(0, 14 * numpy.pi, len(dipping))))

    _, hard = lay_lines(Surface.of(points, triangles), [Line(dipping, closed=True)])

    assert len(hard) >= 0.95 * AROUND


def test_lay_lines_holds_nothing_where_a_flat_sheet_would_fold():
    across = numpy.arange(12.0)
    points = numpy.stack((*numpy.meshgrid(across, across), numpy.zeros((12, 12))), axis=-1)
    first = (numpy.arange(11)[:, None] * 12 + numpy.arange(11)).ravel()
    triangles = numpy.concatenate(
        (
            numpy.stack((first, first + 1, first + 13), axis=1),
            numpy.stack((first, first + 13, first + 12), axis=1),
        )
    )
    surface = Surface.of(points.reshape(-1, 3), triangles)
    crossing = [Line(numpy.array([[1.0, y, 0], [10.0, y, 0]]), closed=False) for y in (5.1, 5.4)]

    laid, _ = lay_lines(surface, crossing)

    assert (laid.normals[:, 2] > 0).all()


def test_lay_lines_holds_an_unbroken_line_even_where_it_does_not_fit():
    points, quads = thin_tube(AROUND, ALONG)
    triangles = numpy.concatenate((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))
    surface = Surface.of(points, triangles)
    # Up and down over the end of the wall, with no room to follow it.
    jumping = rim_at(2.0, 60).points
    jumping[::2, 2] -= 0.12
    line = Line(jumping, closed=True)

    _, broken = lay_lines(surface, [line])
    _, whole = lay_lines(surface, [line], range(1))

    assert len(broken) < len(whole)
    assert (numpy.bincount(whole.ravel(), minlength=len(points)) != 1).all()
