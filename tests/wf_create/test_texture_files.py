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
        ("Shark-2", "Shark-2"),
        ("Great White Shark.001", "Great_White_Shark_001_990787"),
        ('a<b>c:"d/e\\f|g?h*', "a_b_c_d_e_f_g_h_79e742"),
        ("...", "Model_6eae3a"),
        ("", "Model_da39a3"),
    ],
)
def test_safe_name_keeps_only_path_safe_characters(object_name, expected):
    assert safe_name(object_name) == expected


def test_names_that_clean_to_the_same_text_still_differ():
    names = {safe_name(name) for name in ("Rock.001", "Rock 001", "Rock_001", "岩", "石")}

    assert len(names) == 5


def test_windows_device_names_are_never_used_alone():
    assert safe_name("con").startswith("con_")
    assert safe_name("COM1").startswith("COM1_")


def test_a_long_name_is_cut_to_keep_paths_short():
    assert len(safe_name("x" * 90 + ".001")) == 40 + 7


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        (MapKind.COLOR, "T_Car_001_9b6f08_BaseColor.png"),
        (MapKind.METAL, "T_Car_001_9b6f08_Metallic.png"),
        (MapKind.ROUGHNESS, "T_Car_001_9b6f08_Roughness.png"),
        (MapKind.AO, "T_Car_001_9b6f08_AO.png"),
    ],
)
def test_map_file_name_follows_the_engine_convention(kind, expected):
    assert map_file_name("Car.001", kind) == expected


def test_texture_folder_sits_beside_the_blend():
    folder = texture_folder(str(Path("/work/scene.blend")), "Car.001")

    assert folder == Path("/work/textures/Car_001_9b6f08")


def test_texture_folder_is_none_for_an_unsaved_blend():
    assert texture_folder("", "Car") is None


def test_material_name_uses_the_object_name():
    assert material_name("Car.001") == "M_Car.001"
