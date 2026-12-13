import pytest

from wf_create.core.versions import base_name, next_version, version_name, visible_versions


@pytest.mark.parametrize(
    ("existing", "expected"),
    [([], 1), ([1], 2), ([1, 2, 3], 4), ([1, 3], 4), ([3, 1], 4)],
)
def test_next_version_follows_the_highest(existing, expected):
    version = next_version(existing)

    assert version == expected


def test_version_name_joins_base_and_version():
    name = version_name("Shark", 3)

    assert name == "Shark v3"


@pytest.mark.parametrize("version", [0, -1])
def test_version_name_rejects_a_non_positive_version(version):
    with pytest.raises(ValueError, match="positive"):
        version_name("Shark", version)


@pytest.mark.parametrize(
    ("image_path", "expected"),
    [
        ("/images/shark.png", "Shark"),
        ("C:\\Users\\me\\great_white-shark.PNG", "Great White Shark"),
        ("//refs/old__boat--v2.jpg", "Old Boat V2"),
        ("shark's_fin.png", "Shark's Fin"),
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


def test_visible_versions_shows_only_the_chosen_one():
    visible = visible_versions(2, [1, 2, 3])

    assert visible == {1: False, 2: True, 3: False}


def test_visible_versions_shows_the_newest_when_the_chosen_one_is_gone():
    visible = visible_versions(5, [1, 3, 2])

    assert visible == {1: False, 2: False, 3: True}


def test_visible_versions_of_nothing_is_empty():
    visible = visible_versions(1, [])

    assert visible == {}
