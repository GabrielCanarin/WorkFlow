# File helpers shared by the runtime: atomic writes, hashing and the "inside the real root" check.
import hashlib
import os
import time
from collections.abc import Callable
from pathlib import Path

Cancelled = Callable[[], bool]

_ATTEMPTS = 10
_BACKOFF_SECONDS = 0.05
_CHUNK = 1024 * 1024


class DownloadCancelled(RuntimeError):  # noqa: N818 - a signal, not a failure
    pass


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


def temporary_path(path: Path) -> Path:
    return path.with_name(path.name + ".tmp")


def write_text_atomic(path: Path, text: str) -> None:
    temporary = temporary_path(path)
    temporary.write_text(text, encoding="utf-8")
    replace_file(temporary, path)


def hash_into(
    update: Callable[[bytes], object],
    path: Path,
    cancelled: Cancelled,
    on_bytes: Callable[[int], None] | None = None,
) -> None:
    done = 0
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK):
            if cancelled():
                raise DownloadCancelled(f"{path.name}: hashing cancelled.")
            update(chunk)
            done += len(chunk)
            if on_bytes is not None:
                on_bytes(done)


def sha256_file(
    path: Path, cancelled: Cancelled, on_bytes: Callable[[int], None] | None = None
) -> str:
    digest = hashlib.sha256()
    hash_into(digest.update, path, cancelled, on_bytes)
    return digest.hexdigest()


def inside_real_root(path: Path, real_root: Path) -> bool:
    return Path(os.path.realpath(path.parent)).is_relative_to(real_root)
