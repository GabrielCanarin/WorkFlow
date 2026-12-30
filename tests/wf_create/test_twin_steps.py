import numpy
import pytest
from near_twins import egg_quads, egg_ring, on_the_knob, ring_with_a_knob
from surface_shapes import cube, flat, ring
from test_surface_coarse import sheet

from wf_create.services import twin_steps
from wf_create.services.polylines import Line
from wf_create.services.step_files import WIDTH_GUIDES, lines_of, saved_lines
from wf_create.services.surface_topology import Surface
from wf_create.services.twin_steps import (
    compare,
    count_flaws,
    design_part,
    divide,
    even,
    sew,
    turn_guides,
)

pytestmark = pytest.mark.blender


def compared(folder, surface: Surface, *heat: str) -> dict[str, numpy.ndarray]:
    points = surface.points / numpy.ptp(surface.points, axis=0).max()
    numpy.savez(folder / "clean.npz", points=points, triangles=surface.triangles)
    compare(2_000, "2000", str(folder / "clean.npz"), str(folder / "twin.npz"), *heat)
    with numpy.load(folder / "twin.npz") as found:
        return dict(found)


def test_compare_finds_nothing_apart_on_a_shape_with_two_equal_sides(tmp_path):
    found = compared(tmp_path, ring())

    assert found["alike"]
    assert not found["apart"].any()


def test_compare_tells_the_knob_from_the_rest(tmp_path):
    surface = ring_with_a_knob()

    found = compared(tmp_path, surface)

    knob = numpy.linalg.norm(surface.points - egg_ring().points, axis=1) > 0.05
    assert found["alike"]
    assert found["apart"][knob].all()
    assert not found["apart"][~on_the_knob(surface.points)].any()


def test_compare_leaves_a_shape_without_two_equal_sides_as_it_is(tmp_path):
    whole = cube()
    lopsided = whole.points * (1, 1, 0.3) * (1 + 0.5 * whole.points[:, :1] * (0, 1, 1))
    lopsided[:, 0] += 0.7 * lopsided[:, 1]

    assert not compared(tmp_path, Surface.of(lopsided, whole.triangles))["alike"]


def test_compare_leaves_a_shape_that_is_hot_on_one_side_as_it_is(tmp_path):
    whole = ring()
    points = whole.points / numpy.ptp(whole.points, axis=0).max()
    # Hot towards +X and +Y: no upright mirror along an axis has two sides alike.
    hot = numpy.repeat((points[:, :1] + points[:, 1:2] > 0).astype(float), 5, axis=1)
    numpy.savez(tmp_path / "heat.npz", points=points, triangles=whole.triangles, levels=hot)

    assert not compared(tmp_path, whole, str(tmp_path / "heat.npz"))["alike"]


def half_sheet(folder) -> dict[str, numpy.ndarray]:
    # A flat shape and quads over the left half of it alone.
    points, triangles = flat(20, 20)
    numpy.savez(folder / "clean.npz", detailed=points / 20, points=points / 20, triangles=triangles)
    points, quads = sheet(5, 10)
    return {"points": points * (0.5, 1, 1), "quads": quads}


def test_count_flaws_counts_the_part_of_the_shape_that_is_lost(tmp_path):
    laid = half_sheet(tmp_path)
    numpy.savez(tmp_path / "fitted.npz", **laid)

    # Thirty sides are open, and the forty-five quads too far from the others are missing.
    assert counted(tmp_path, apart=False) == pytest.approx(30 + 15 * 45, abs=30)


def test_count_flaws_leaves_out_what_only_one_side_has(tmp_path):
    laid = half_sheet(tmp_path)
    numpy.savez(tmp_path / "fitted.npz", **laid)

    assert counted(tmp_path, apart=True) == pytest.approx(30)


def counted(folder, *, apart: bool) -> float:
    # The plane is beside the sheet, so that all of it is on the side that was made.
    twin = {"turn": 0.0, "place": -1.0, "apart": numpy.full(21 * 21, apart)}
    numpy.savez(folder / "twin.npz", **twin)
    names = ("clean.npz", "twin.npz", "fitted.npz", "flaws.npy")
    count_flaws(0, "1", *(str(folder / name) for name in names))
    return float(numpy.load(folder / "flaws.npy"))


def test_sew_refuses_quads_that_lose_too_much_of_the_shape(tmp_path):
    laid = half_sheet(tmp_path)
    numpy.savez(tmp_path / "surface.npz", smooth=0.0)
    numpy.savez(tmp_path / "twin.npz", turn=0.0, place=0.0)
    part, quad = numpy.full(50, -1), 0.1
    numpy.savez(tmp_path / "divided.npz", part=part, quad=quad, **laid)

    names = ("surface.npz", "clean.npz", "twin.npz", "divided.npz", "fitted.npz")
    with pytest.raises(ValueError, match="do not fit"):
        sew(0, *(str(tmp_path / name) for name in names))


def half_turned(points: numpy.ndarray, here: numpy.ndarray, reach: float) -> numpy.ndarray:
    # On the spot, so that the quads around it go through each other.
    near = numpy.linalg.norm(points - here, axis=1) < reach
    return numpy.where(near[:, None], 2 * here - points, points)


def divided(folder, points: numpy.ndarray, **told: numpy.ndarray) -> dict[str, numpy.ndarray]:
    # The quads of one side of an egg and their reflection, on an egg.
    shape, (_, quads) = egg_ring(), egg_quads()
    detailed = {"points": shape.points, "detailed": shape.points, "triangles": shape.triangles}
    numpy.savez(folder / "clean.npz", **detailed)
    apart = numpy.zeros(len(shape.points), dtype=bool)
    numpy.savez(folder / "twin.npz", turn=0.0, place=0.0, apart=apart, **told)
    closing = numpy.zeros(len(shape.triangles), dtype=bool)
    numpy.savez(folder / "shape.npz", closing=closing, **detailed)
    numpy.savez(folder / "fitted.npz", points=points, quads=quads)
    names = (f"{name}.npz" for name in ("clean", "twin", "shape", "fitted"))
    divide(0, "-1", *(str(folder / name) for name in names), "", str(folder / "divided.npz"))
    with numpy.load(folder / "divided.npz") as found:
        return dict(found)


def test_divide_leaves_quads_that_fit_the_other_side_whole(tmp_path):
    assert divided(tmp_path, egg_quads()[0])["parts"] == 0


def test_divide_opens_the_place_where_the_brought_over_quads_go_through_each_other(
    tmp_path, monkeypatch
):
    points = egg_quads()[0]
    here = points[5 * 24 + 12]
    monkeypatch.setattr(
        twin_steps, "_on_own_side", lambda points, *_: half_turned(points, here, 0.2)
    )

    found = divided(tmp_path, points)

    assert found["parts"] == 1
    # Reason enough to look for quads that fit.
    assert found["lost0"] > 8
    part = found["points0"]
    assert numpy.linalg.norm(part - here, axis=1).max() < 1
    assert (part[:, 0] > 0).all()


def test_divide_opens_the_place_where_something_was_asked_for_on_one_side_only(tmp_path):
    points = egg_quads()[0]
    here = points[5 * 24 + 12]
    alone = numpy.linalg.norm(egg_ring().points - here, axis=1) < 0.3

    found = divided(tmp_path, points, alone=alone)

    assert found["parts"] == 1
    # Even quads that fit are better than those of the other side.
    assert found["lost0"] > 8
    assert (found["points0"][:, 0] > 0).all()


def test_divide_leaves_knots_no_larger_than_those_of_the_side_that_was_made(tmp_path, monkeypatch):
    points = egg_quads()[0]
    here, there = points[5 * 24 + 12], points[19 * 24 + 12]
    monkeypatch.setattr(
        twin_steps, "_on_own_side", lambda points, *_: half_turned(points, here, 0.2)
    )

    assert divided(tmp_path, half_turned(points, there, 0.3))["parts"] == 0


def test_even_turns_the_paint_like_the_shape(tmp_path):
    ring_of_quads, names = ring(48, 24), ("given", "clean", "twin", "even", "surface")
    points = ring_of_quads.points
    shape = {"points": points, "detailed": points, "triangles": ring_of_quads.triangles}
    places, ways = numpy.array([(1.4, 0.0, 0.1)]), numpy.array([(1.0, 0.0, 0.0)])
    paint = {"facing": ways, "paint": numpy.ones((1, 2)), "paint_places": places}
    numpy.savez(tmp_path / "given.npz", points=points, **paint)
    numpy.savez(tmp_path / "clean.npz", **shape, **saved_lines("corner", []))
    apart = numpy.zeros(len(points), dtype=bool)
    numpy.savez(tmp_path / "twin.npz", turn=90.0, place=0.0, apart=apart)

    even(0, "1", *(str(tmp_path / f"{name}.npz") for name in names))

    with numpy.load(tmp_path / "surface.npz") as turned:
        assert turned["paint_places"] == pytest.approx(numpy.array([(0, 1.4, 0.1)]))
        assert turned["facing"] == pytest.approx(numpy.array([(0, 1.0, 0)]))


def test_turn_guides_turns_them_like_the_shape(tmp_path):
    ring_of_three = Line(numpy.array([(1.0, 0, 0), (0, 1, 0), (1, 0, 3)]), closed=True)
    numpy.savez(tmp_path / "guides.npz", **saved_lines(WIDTH_GUIDES, [ring_of_three]))
    numpy.savez(tmp_path / "twin.npz", turn=90.0)

    turn_guides(0, *(str(tmp_path / f"{name}.npz") for name in ("guides", "twin", "turned")))

    with numpy.load(tmp_path / "turned.npz") as turned:
        (line,) = lines_of(turned, WIDTH_GUIDES)
    assert line.closed
    assert line.points == pytest.approx(numpy.array([(0.0, 1, 0), (-1, 0, 0), (0, 1, 3)]))


def test_design_part_lays_rows_along_the_guides_of_the_whole_mesh(tmp_path):
    points, triangles = flat(20, 20)
    numpy.savez(tmp_path / "part.npz", points=points / 20, triangles=triangles)
    along = numpy.linspace(0, 1, 40)
    line = numpy.stack((along, numpy.full(40, 0.52), numpy.zeros(40)), axis=1)
    guides = {"whole_points": line, "whole_ends": [40], "whole_closed": [False]}
    numpy.savez(tmp_path / "divided.npz", **guides)

    design_part(100, *(str(tmp_path / f"{name}.npz") for name in ("part", "divided", "flow")))

    with numpy.load(tmp_path / "flow.npz") as flow:
        assert len(flow["rows"]) > 10
        assert flow["rows"][:, 1] == pytest.approx(0.52, abs=0.03)


def test_divide_puts_the_quads_back_one_place_after_the_other_where_no_room_is_enough(
    tmp_path, monkeypatch
):
    points = egg_quads()[0]
    here, there, made = points[8 * 24], points[40 * 24], []

    def never_fitting(points, quads, out, *_):
        made.append(int(out.sum()))
        return (), twin_steps.openings(quads[~out], numpy.zeros(len(points), dtype=bool))[:1]

    def half_turned_twice(points, *_):
        return half_turned(half_turned(points, here, 0.2), there, 0.2)

    monkeypatch.setattr(twin_steps, "_on_own_side", half_turned_twice)
    monkeypatch.setattr(twin_steps, "patches", never_fitting)

    assert divided(tmp_path, points)["parts"] == 0
    # Room is made three times, and after that no more.
    assert made[0] < made[1] < made[2] < made[3] > made[4]
    assert len(made) == 5
