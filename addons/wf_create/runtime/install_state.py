# The install state file, shared by the installer and the background downloads.
import threading
from collections.abc import Callable

from ..core.engine_cli import EnginePaths
from ..core.install_plan import InstallState, dump_state, load_state
from .files import replace_file

_WRITE_LOCK = threading.RLock()


def read_state(paths: EnginePaths) -> InstallState:
    with _WRITE_LOCK:
        file = paths.state_file
        if not file.is_file():
            return InstallState()
        return load_state(file.read_text(encoding="utf-8"))


def update_state(
    paths: EnginePaths, change: Callable[[InstallState], InstallState]
) -> InstallState:
    # Every read-modify-write goes through here: two threads must never overwrite each other.
    with _WRITE_LOCK:
        updated = change(read_state(paths))
        temporary = paths.state_file.with_name(paths.state_file.name + ".tmp")
        temporary.write_text(dump_state(updated), encoding="utf-8")
        replace_file(temporary, paths.state_file)
        return updated
