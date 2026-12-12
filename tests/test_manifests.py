import re
import tomllib
from pathlib import Path

import pytest

ADDONS_DIR = Path(__file__).parents[1] / "addons"
MANIFESTS = sorted(ADDONS_DIR.glob("*/blender_manifest.toml"))
MINIMUM_BLENDER = "5.2.0"
SEMVER = re.compile(r"^\d+\.\d+\.\d+$")


def load(manifest: Path) -> dict:
    with manifest.open("rb") as file:
        return tomllib.load(file)


def test_every_addon_folder_has_a_manifest():
    addon_dirs = {path.name for path in ADDONS_DIR.iterdir() if path.is_dir()}

    assert addon_dirs == {manifest.parent.name for manifest in MANIFESTS}


@pytest.mark.parametrize("manifest", MANIFESTS, ids=lambda path: path.parent.name)
def test_manifest_id_matches_folder_and_prefix(manifest):
    data = load(manifest)

    assert data["id"] == manifest.parent.name
    assert data["id"].startswith("wf_")


@pytest.mark.parametrize("manifest", MANIFESTS, ids=lambda path: path.parent.name)
def test_manifest_follows_project_policy(manifest):
    data = load(manifest)

    assert data["schema_version"] == "1.0.0"
    assert data["type"] == "add-on"
    assert SEMVER.match(data["version"])
    assert data["blender_version_min"] == MINIMUM_BLENDER
    assert data["license"] == ["SPDX:GPL-3.0-or-later"]


@pytest.mark.parametrize("manifest", MANIFESTS, ids=lambda path: path.parent.name)
def test_manifest_permission_reasons_are_short_sentences_without_period(manifest):
    reasons = load(manifest).get("permissions", {}).values()

    for reason in reasons:
        assert not reason.endswith(".")
        assert len(reason) <= 64
