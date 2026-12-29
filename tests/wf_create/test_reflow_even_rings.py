import numpy
import pytest
from quad_doubles import needs_engine
from reflow_posts import COLUMNS, post, tube_of_net

from wf_create.reflow.tubes.even_rings import Parted, even_rings
from wf_create.reflow.tubes.ring_net import Ending, ring_net
from wf_create.reflow.tubes.sheet import Sheet

pytestmark = [pytest.mark.blender, needs_engine]


def test_even_rings_finds_every_row_that_closes_once():
    sheet = Sheet(post())

    rings = even_rings(sheet)

    level = [ring for ring in rings if len(ring) == COLUMNS]
    assert len(level) == 42
    assert all(sheet.grid.valence[ring].tolist() == [4] * len(ring) for ring in rings)
    assert len({frozenset(ring) for ring in rings}) == len(rings)


def test_even_rings_leaves_out_rows_over_irregular_vertices():
    net = ring_net(20, 9, [Ending(3, 0.5, 2)])

    rings = even_rings(Sheet(tube_of_net(net, numpy.arange(10), 3)))

    heights = sorted(net.rings[ring].max() for ring in rings if len(ring) in {16, 20})
    assert heights == [1, 2, 6, 7, 8]


def test_parted_tells_sleeves_from_caps():
    sheet = Sheet(post())
    level = [ring for ring in even_rings(sheet) if len(ring) == COLUMNS][:2]
    parted = Parted(sheet, level)

    holes = sorted((parted.holes(patch), len(patch.rings)) for patch in parted.patches)

    assert holes == [(0, 1), (0, 1), (1, 2)]
    assert sum(len(patch.quads) for patch in parted.patches) == len(sheet.mesh.quads)
