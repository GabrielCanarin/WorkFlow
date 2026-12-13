# File replacement that survives another process briefly holding the target open (Windows).
import time
from pathlib import Path

_ATTEMPTS = 10
_BACKOFF_SECONDS = 0.05


def replace_file(source: Path, target: Path) -> None:
    for attempt in range(_ATTEMPTS):
        try:
            source.replace(target)
        except PermissionError:
            if attempt == _ATTEMPTS - 1:
                raise
            time.sleep(_BACKOFF_SECONDS)
        else:
            return
