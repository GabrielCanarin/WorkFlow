from pathlib import Path

import pytest

from wf_create.core.texture_files import (
    map_file_name,
    material_name,
    safe_name,
    texture_folder,
)
from wf_create.core.texture_graph import MapKind


@pytest.mark.parametrize(
    ("object_name", "expected"),
    [
        ("Shark", "Shark"),
        ("Great White Shark.001", "Great_White_Shark_001"),
        ('a<b>c:"d/e\\f|g?h*', "a_b_c_d_e_f_g_h"),
        ("...", "Model"),
        ("", "Model"),
    ],
)
def test_safe_name_keeps_only_path_safe_characters(object_name, expected):
    assert safe_name(object_name) == expected


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        (MapKind.COLOR, "T_Car_001_BaseColor.png"),
        (MapKind.METAL, "T_Car_001_Metallic.png"),
        (MapKind.ROUGHNESS, "T_Car_001_Roughness.png"),
        (MapKind.AO, "T_Car_001_AO.png"),
    ],
)
def test_map_file_name_follows_the_engine_convention(kind, expected):
    assert map_file_name("Car.001", kind) == expected


def test_texture_folder_sits_beside_the_blend():
    folder = texture_folder(str(Path("/work/scene.blend")), "Car.001")

    assert folder == Path("/work/textures/Car_001")


def test_texture_folder_is_none_for_an_unsaved_blend():
    assert texture_folder("", "Car") is None


def test_material_name_uses_the_object_name():
    assert material_name("Car.001") == "M_Car.001"
