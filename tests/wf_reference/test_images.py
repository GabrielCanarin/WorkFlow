from pathlib import Path

import pytest

from wf_reference.core.images import is_supported, reference_name


@pytest.mark.parametrize("name", ["concept.png", "concept.JPG", "scan.tiff", "hdr.exr"])
def test_is_supported_known_extension_returns_true(name):
    assert is_supported(Path(name))


@pytest.mark.parametrize("name", ["notes.txt", "model.blend", "no_extension"])
def test_is_supported_unknown_extension_returns_false(name):
    assert not is_supported(Path(name))


def test_reference_name_prefixes_file_stem():
    assert reference_name(Path("/art/robot_front.png")) == "REF_robot_front"
