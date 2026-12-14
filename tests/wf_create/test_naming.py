import pytest

from wf_create.core.naming import base_name


@pytest.mark.parametrize(
    ("image_path", "expected"),
    [
        ("/images/shark.png", "Shark"),
        ("C:\\Users\\me\\great_white-shark.PNG", "Great White Shark"),
        ("//refs/old__boat--v2.jpg", "Old Boat V2"),
        ("shark's_fin.png", "Shark's Fin"),
        ("C:\\engine\\output\\lantern_glass_00002_.png", "Lantern Glass"),
        ("/images/car_00002.png", "Car 00002"),
    ],
)
def test_base_name_turns_the_file_stem_into_a_title(image_path, expected):
    name = base_name(image_path)

    assert name == expected


@pytest.mark.parametrize("image_path", ["", "/images/", "/images/___.png", "/images/-_-.png"])
def test_base_name_without_a_stem_is_model(image_path):
    name = base_name(image_path)

    assert name == "Model"


def test_base_name_keeps_at_most_48_characters():
    name = base_name(f"/images/{'a' * 30}_{'b' * 30}.png")

    assert len(name) <= 48
    assert name == ("A" + "a" * 29 + " " + "B" + "b" * 16)


def test_base_name_does_not_end_with_a_space_after_cutting():
    name = base_name(f"/images/{'a' * 47}_bcd.png")

    assert name == "A" + "a" * 46
