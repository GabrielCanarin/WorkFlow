# Opens the compiled libraries that take over the slow sums and searches of the services.
import ctypes
import sys
from collections.abc import Mapping
from pathlib import Path

_BIN = Path(__file__).resolve().parents[1] / "quad_engine" / "bin"
_WINDOWS = sys.platform == "win32"

# What a function gives back: `ctypes` takes a whole number unless it is told.
Returned = type | None


def opened(name: str, functions: Mapping[str, Returned]) -> ctypes.CDLL | None:
    # None where the library is missing or is an older one without some of these functions.
    path = _BIN / ("windows-x64" if _WINDOWS else "linux-x64") / name
    try:
        library = ctypes.CDLL(str(path.with_suffix(".dll" if _WINDOWS else ".so")))
        for function, returned in functions.items():
            getattr(library, function).restype = returned
    except (OSError, AttributeError):
        return None
    return library
