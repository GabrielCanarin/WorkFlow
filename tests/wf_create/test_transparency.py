import bpy
import pytest
from blend_builders import save_image

from wf_create.services import transparency
from wf_create.services.transparency import has_transparency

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


@pytest.mark.parametrize("name", ["photo.jpg", "photo.png"])
def test_has_transparency_never_loads_an_image_whose_header_rules_alpha_out(
    scene, tmp_path, monkeypatch, name
):
    path = save_image(tmp_path / name, 8, 8)
    monkeypatch.setattr(transparency, "bpy", None)

    assert has_transparency(path) is False
