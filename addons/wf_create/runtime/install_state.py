# The install state file, shared by the installer and the background downloads.
import threading
from collections.abc import Callable
from pathlib import Path

from ..core.engine_cli import EnginePaths
from ..core.install_plan import InstallState, dump_state, load_state
from .files import replace_file

_WRITE_LOCK = threading.RLock()
Stamp = tuple[int, int]


class _Cache:
    # The panel reads the state on every redraw; the file is parsed again only when it changed.
    def __init__(self) -> None:
        self._entries: dict[Path, tuple[Stamp, InstallState]] = {}

    def get(self, path: Path, stamp: Stamp) -> InstallState | None:
        entry = self._entries.get(path)
        return entry[1] if entry is not None and entry[0] == stamp else None

    def put(self, path: Path, stamp: Stamp, state: InstallState) -> None:
        self._entries[path] = (stamp, state)


_CACHE = _Cache()


def _stamp(path: Path) -> Stamp | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


def read_state(paths: EnginePaths) -> InstallState:
    with _WRITE_LOCK:
        file = paths.state_file
        stamp = _stamp(file)
        if stamp is None or not file.is_file():
            return InstallState()
        cached = _CACHE.get(file, stamp)
        if cached is not None:
            return cached
        state = load_state(file.read_text(encoding="utf-8"))
        _CACHE.put(file, stamp, state)
        return state


def update_state(
    paths: EnginePaths, change: Callable[[InstallState], InstallState]
) -> InstallState:
    # Every read-modify-write goes through here: two threads must never overwrite each other.
    with _WRITE_LOCK:
        updated = change(read_state(paths))
        temporary = paths.state_file.with_name(paths.state_file.name + ".tmp")
        temporary.write_text(dump_state(updated), encoding="utf-8")
        replace_file(temporary, paths.state_file)
        stamp = _stamp(paths.state_file)
        if stamp is not None:
            _CACHE.put(paths.state_file, stamp, updated)
        return updated
