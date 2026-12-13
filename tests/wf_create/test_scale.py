import pytest

from wf_create.core.scale import mesh_scale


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
