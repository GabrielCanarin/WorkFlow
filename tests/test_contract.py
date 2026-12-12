import importlib
from pathlib import Path

import pytest

ADDONS_DIR = Path(__file__).parents[1] / "addons"
ADDON_IDS = sorted(manifest.parent.name for manifest in ADDONS_DIR.glob("*/blender_manifest.toml"))
SHARED_KEYS = {"STAGE_KEY": "wf_stage", "SOURCE_IMAGE_KEY": "wf_source_image"}


@pytest.mark.parametrize("addon_id", ADDON_IDS)
def test_stage_contract_uses_shared_keys(addon_id):
    contract = importlib.import_module(f"{addon_id}.core.contract")

    for name, value in SHARED_KEYS.items():
        assert getattr(contract, name) == value


def test_stage_names_are_unique():
    stages = [importlib.import_module(f"{addon_id}.core.contract").STAGE for addon_id in ADDON_IDS]

    assert len(stages) == len(set(stages))
