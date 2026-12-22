import re
import tomllib
from pathlib import Path

ADDONS_DIR = Path(__file__).parents[1] / "addons"
ADDON_ID = "wf_create"
SEMVER = re.compile(r"^\d+\.\d+\.\d+$")


def manifest() -> dict:
    with (ADDONS_DIR / ADDON_ID / "blender_manifest.toml").open("rb") as file:
        return tomllib.load(file)


def test_the_project_ships_one_plugin():
    folders = {path.name for path in ADDONS_DIR.iterdir() if path.is_dir()}

    assert folders == {ADDON_ID}


def test_manifest_follows_project_policy():
    data = manifest()

    assert data["id"] == ADDON_ID
    assert data["name"] == "WorkFlow."
    assert data["website"] == "https://github.com/GabrielCanarin/WorkFlow"
    assert data["schema_version"] == "1.0.0"
    assert data["type"] == "add-on"
    assert SEMVER.match(data["version"])
    assert data["blender_version_min"] == "5.2.0"
    assert data["license"] == ["SPDX:GPL-3.0-or-later"]


def test_manifest_tagline_fits_the_extensions_list():
    tagline = manifest()["tagline"]

    assert len(tagline) <= 64
    assert not tagline.endswith(".")
    assert "Stage" not in tagline


def test_manifest_permission_reasons_are_short_sentences_without_period():
    for reason in manifest()["permissions"].values():
        assert not reason.endswith(".")
        assert len(reason) <= 64
