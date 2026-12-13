import pytest

from wf_create.core.scale import mesh_scale, reference_height, subject_fraction, subject_height
from wf_reference.core.framing import PixelSize, View, place


@pytest.mark.parametrize("pixels", [PixelSize(100, 200), PixelSize(300, 100)])
@pytest.mark.parametrize("height_axis", [1.0, 2.5])
def test_reference_height_inverts_stage_one_framing(pixels, height_axis):
    placement = place(pixels, 1.8, View.FRONT)

    height = reference_height(placement.display_size, pixels.aspect, height_axis)

    assert height == pytest.approx(1.8 * height_axis)


@pytest.mark.parametrize(
    ("display_size", "aspect", "height_axis"),
    [(0.0, 1.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, 0.0), (-1.0, 1.0, 1.0)],
)
def test_reference_height_rejects_non_positive_values(display_size, aspect, height_axis):
    with pytest.raises(ValueError, match="must be positive"):
        reference_height(display_size, aspect, height_axis)


def test_subject_fraction_of_half_the_image():
    fraction = subject_fraction(100, 200)

    assert fraction == pytest.approx(0.5)


def test_subject_fraction_of_a_full_image_is_one():
    fraction = subject_fraction(200, 200)

    assert fraction == pytest.approx(1.0)


@pytest.mark.parametrize("subject_rows", [0, -1])
def test_subject_fraction_rejects_an_empty_mask(subject_rows):
    with pytest.raises(ValueError, match="empty"):
        subject_fraction(subject_rows, 200)


@pytest.mark.parametrize(("subject_rows", "image_height"), [(1, 0), (5, -3), (201, 200)])
def test_subject_fraction_rejects_rows_outside_the_image(subject_rows, image_height):
    with pytest.raises(ValueError, match="image height"):
        subject_fraction(subject_rows, image_height)


def test_subject_height_uses_the_reference_when_present():
    height = subject_height(1.8, 0.5, 3.0)

    assert height == pytest.approx(0.9)


def test_subject_height_uses_the_typed_height_without_reference():
    height = subject_height(None, 0.5, 3.0)

    assert height == pytest.approx(3.0)


@pytest.mark.parametrize(
    ("reference", "fraction", "typed_height"),
    [(0.0, 0.5, 1.0), (1.8, 0.0, 1.0), (1.8, 1.5, 1.0), (None, 0.5, 0.0), (None, 0.5, -2.0)],
)
def test_subject_height_rejects_invalid_values(reference, fraction, typed_height):
    with pytest.raises(ValueError):
        subject_height(reference, fraction, typed_height)


def test_mesh_scale_brings_the_mesh_to_the_target_height():
    scale = mesh_scale(2.0, 0.9)

    assert scale == pytest.approx(0.45)


@pytest.mark.parametrize("mesh_height", [0.0, 1e-12, -1.0])
def test_mesh_scale_rejects_a_flat_mesh(mesh_height):
    with pytest.raises(ValueError, match="flat"):
        mesh_scale(mesh_height, 0.9)


@pytest.mark.parametrize("target", [0.0, -1.0])
def test_mesh_scale_rejects_a_non_positive_target(target):
    with pytest.raises(ValueError, match="must be positive"):
        mesh_scale(1.0, target)


def test_reference_of_half_filled_image_gives_a_mesh_of_half_its_height():
    pixels = PixelSize(1000, 2000)
    placement = place(pixels, 1.8, View.FRONT)
    reference = reference_height(placement.display_size, pixels.aspect, 1.0)
    fraction = subject_fraction(1000, 2000)

    scale = mesh_scale(1.0, subject_height(reference, fraction, 3.0))

    assert scale == pytest.approx(0.9)
