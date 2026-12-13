import bpy
import pytest
from blend_builders import save_image

from wf_create.services.subject import has_transparency

pytestmark = pytest.mark.blender


@pytest.fixture
def scene(registered):
    bpy.ops.wm.read_homefile(use_empty=True)
    return bpy.context.scene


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
