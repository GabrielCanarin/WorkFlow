# Run by a second Blender in the background: the whole reflow path of the mesh in the folder it is
# started in.
import importlib
import os
import signal
import sys
import threading
from pathlib import Path
from types import ModuleType

ADDON = Path(__file__).resolve().parent


def _end_with_the_other(processes: ModuleType, told: int) -> None:
    # Nobody writes there: reading ends when the process that started this one is gone.
    os.read(told, 1)
    processes.end_this_tree()


def main() -> None:
    # Asked to stop, it leaves in good order: the programs it started would go on without it.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    # The add-on is a package inside a folder this Blender knows nothing about.
    if str(ADDON.parent) not in sys.path:
        sys.path.append(str(ADDON.parent))
    processes = importlib.import_module(f"{ADDON.name}.runtime.processes")
    processes.hold_this_tree()
    told = processes, processes.moved_input()
    threading.Thread(target=_end_with_the_other, args=told, daemon=True).start()
    importlib.import_module(f"{ADDON.name}.reflow.path").run(Path.cwd())


if __name__ == "__main__":
    main()
