import bpy
import pytest
from blend_builders import save_image

from wf_create.services.subject import has_transparency, subject_rows

pytestmark = pytest.mark.blender


@pytest.fixture
def scene(registered):
    bpy.ops.wm.read_homefile(use_empty=True)
    return bpy.context.scene


@pytest.mark.parametrize(
    ("white_rows", "expected"),
    [(range(2, 12), (10, 20)), (range(1, 4), (3, 20)), (range(15, 20), (5, 20))],
)
def test_subject_rows_spans_the_white_rows(scene, tmp_path, white_rows, expected):
    mask = save_image(tmp_path / "mask.png", 8, 20, white_rows=white_rows)
    images_before = len(bpy.data.images)

    rows = subject_rows(mask)

    assert rows == expected
    assert len(bpy.data.images) == images_before


def test_subject_rows_spans_from_the_first_to_the_last_white_row(scene, tmp_path):
    mask = save_image(tmp_path / "mask.png", 8, 20, white_rows=[*range(2, 4), *range(10, 12)])

    rows = subject_rows(mask)

    assert rows == (10, 20)


def test_subject_rows_rejects_an_empty_mask(scene, tmp_path):
    mask = save_image(tmp_path / "mask.png", 8, 20)

    with pytest.raises(ValueError, match="empty"):
        subject_rows(mask)

    assert not bpy.data.images


@pytest.mark.parametrize(
    ("background_alpha", "expected"), [(None, False), (1.0, False), (0.98, False), (0.0, True)]
)
def test_has_transparency_reads_the_alpha_of_the_file(scene, tmp_path, background_alpha, expected):
    path = save_image(
        tmp_path / "subject.png", 8, 20, range(5, 15), background_alpha=background_alpha
    )

    transparent = has_transparency(path)

    assert transparent is expected
    assert not bpy.data.images
