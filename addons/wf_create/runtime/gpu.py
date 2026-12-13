# GPU query: ask nvidia-smi for name, VRAM and driver.
import os
import shutil
import subprocess
from collections.abc import Callable

from ..core.profiles import Gpu, parse_nvidia_smi

_COMMAND = [
    "nvidia-smi",
    "--query-gpu=name,memory.total,driver_version",
    "--format=csv,noheader,nounits",
]
_TIMEOUT_SECONDS = 10


def query_gpus(run_text: Callable[[list[str]], str] | None = None) -> list[Gpu]:
    try:
        return parse_nvidia_smi((run_text or _run_nvidia_smi)(_COMMAND))
    except (OSError, subprocess.SubprocessError, TimeoutError):
        return []


def _run_nvidia_smi(command: list[str]) -> str:
    executable = shutil.which(command[0])
    if executable is None:
        raise FileNotFoundError(command[0])

    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    result = subprocess.run(
        [executable, *command[1:]],
        capture_output=True,
        text=True,
        timeout=_TIMEOUT_SECONDS,
        creationflags=flags,
        check=True,
    )
    return result.stdout
