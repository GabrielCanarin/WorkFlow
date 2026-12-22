import re
from pathlib import Path

import pytest

from wf_create.core.requirements import Machine, check

ROOT = Path(__file__).parents[1]
READMES = ("README.md", "README.pt-BR.md")
MAX_IMAGE_BYTES = 5 * 1024 * 1024


def _read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def _images(name: str) -> list[str]:
    return re.findall(r"docs/images/[\w.-]+", _read(name))


def test_english_readme_links_to_portuguese_translation():
    assert "**English** | [Português](README.pt-BR.md)" in _read("README.md")


def test_portuguese_readme_links_back_to_english():
    assert "[English](README.md) | **Português**" in _read("README.pt-BR.md")


@pytest.mark.parametrize("name", READMES)
def test_readme_is_titled_with_the_plugin_name(name):
    assert "\n# WorkFlow.\n" in _read(name)


@pytest.mark.parametrize("name", READMES)
def test_readme_links_to_the_repository_by_its_current_address(name):
    addresses = re.findall(r"github\.com/GabrielCanarin/([\w.-]+)", _read(name))

    assert set(addresses) == {"WorkFlow"}


@pytest.mark.parametrize("name", READMES)
def test_readme_shows_pictures_that_exist_and_load_fast(name):
    images = _images(name)

    assert images
    assert all((ROOT / image).stat().st_size < MAX_IMAGE_BYTES for image in images)


def test_translated_readme_shows_the_same_pictures():
    assert _images("README.pt-BR.md") == _images("README.md")


@pytest.mark.parametrize("name", READMES)
def test_readme_asks_for_the_minimum_the_installer_checks(name):
    nothing = Machine((), 0, 0, "Windows", "11", True)
    minimums = [re.findall(r"\d+ GB", finding.minimum) for finding in check(nothing)]

    readme = _read(name)

    assert all(size in readme for sizes in minimums for size in sizes)
