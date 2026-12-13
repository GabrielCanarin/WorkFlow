from pathlib import Path

import pytest

from wf_create.core.sources import FILE_FILTER, ImageSource, is_supported


@pytest.mark.parametrize("name", ["shark.png", "car.JPG", "lantern.webp", "witch.tiff"])
def test_is_supported_accepts_images_the_engine_reads(name):
    assert is_supported(Path(name))


@pytest.mark.parametrize("name", ["notes.txt", "scan.exr", "model.glb", "png"])
def test_is_supported_rejects_other_files(name):
    assert not is_supported(Path(name))


def test_file_filter_lists_every_supported_extension():
    assert "*.png" in FILE_FILTER.split(";")
    assert all(pattern.startswith("*.") for pattern in FILE_FILTER.split(";"))


def test_image_sources_are_stable_upper_snake_values():
    assert [source.value for source in ImageSource] == ["REFERENCE", "FILE"]
