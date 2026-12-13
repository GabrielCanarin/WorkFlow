# Where the engine lives: one fixed per-user folder, so nobody has to choose.
from collections.abc import Mapping
from pathlib import Path

_FOLDER = Path("WorkFlow") / "Engine"


def default_engine_root(windows: bool, env: Mapping[str, str], home: Path) -> Path:
    if windows:
        base = env.get("LOCALAPPDATA") or home / "AppData" / "Local"
    else:
        base = env.get("XDG_DATA_HOME") or home / ".local" / "share"
    return Path(base) / _FOLDER
