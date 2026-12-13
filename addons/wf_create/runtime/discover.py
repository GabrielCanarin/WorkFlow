# Finds model files the user already has: known ComfyUI folders, hashing only name+size matches.
# Files found here are only ever opened for reading.
import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path

from ..core.manifest import RemoteFile
from ..core.model_match import Found, candidates
from . import machine
from .fetch import Cancelled, DownloadCancelled
from .files import replace_file

Progress = Callable[[float], None]

_CHUNK = 8 * 1024**2
_BASE_KEYS = ("basePath", "base_path")


def known_roots(home: Path, appdata: Path | None, drives: tuple[Path, ...] = ()) -> list[Path]:
    roots: list[Path] = []
    if appdata is not None:
        for name in ("installations.json", "config.json"):
            roots += _desktop_folders(appdata / "ComfyUI" / name)
    documents = home / "Documents"
    folders = [documents / "ComfyUI"]
    if documents.is_dir():
        folders += sorted(documents.glob("ComfyUI-*"))
    roots += [folder for folder in folders if (folder / "models").is_dir()]
    roots += [parent / "ComfyUI_windows_portable" / "ComfyUI" for parent in (home, *drives)]
    return list(dict.fromkeys(root for root in roots if root.is_dir()))


def machine_roots(extra: list[Path]) -> list[Path]:
    appdata = os.environ.get("APPDATA")
    drives = tuple(root for root, _ in machine.list_drives()) if os.name == "nt" else ()
    known = known_roots(Path.home(), Path(appdata) if appdata else None, drives)
    return list(dict.fromkeys([*extra, *known]))


def likely_present(roots: list[Path], wanted: list[RemoteFile]) -> set[str]:
    # Name and size only: a quick estimate for the panel, the install still checks SHA-256.
    return set(candidates(wanted, _walk(roots, wanted, lambda: False, None)))


def scan(  # noqa: PLR0913, PLR0917 - roots, wanted, cache, cancel and the two optional hooks
    roots: list[Path],
    wanted: list[RemoteFile],
    cache: Path,
    cancelled: Cancelled,
    progress: Progress | None = None,
    skip: Path | None = None,
) -> dict[str, Path]:
    matches = candidates(wanted, _walk(roots, wanted, cancelled, skip))
    entries = _load_cache(cache)
    expected = {file.id: file.sha256 for file in wanted}
    total = sum(item.size for options in matches.values() for item in options) or 1
    done = 0
    reused: dict[str, Path] = {}

    for file_id, options in matches.items():
        for option in options:

            def on_bytes(count: int, base: int = done) -> None:
                if progress is not None:
                    progress((base + count) / total)

            try:
                digest = _digest(option, entries, cache, on_bytes, cancelled)
            except OSError:
                continue
            done += option.size
            if digest == expected[file_id]:
                reused[file_id] = option.path
                break
    if progress is not None:
        progress(1.0)
    return reused


def still_valid(reused: dict[str, Path], cache: Path) -> dict[str, Path]:
    entries = _load_cache(cache)
    valid: dict[str, Path] = {}
    for file_id, path in reused.items():
        try:
            stat = path.stat()
        except OSError:
            continue
        entry = entries.get(str(path))
        if (
            path.is_file()
            and isinstance(entry, dict)
            and entry.get("size") == stat.st_size
            and entry.get("mtime_ns") == stat.st_mtime_ns
        ):
            valid[file_id] = path
    return valid


def _desktop_folders(config: Path) -> list[Path]:
    try:
        data = json.loads(config.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [Path(text) for text in _base_paths(data)]


def _base_paths(data: object) -> list[str]:
    if isinstance(data, str):
        return [data] if data else []
    if isinstance(data, list):
        return [text for item in data for text in _base_paths(item)]
    if not isinstance(data, dict):
        return []
    own = [value for key in _BASE_KEYS if isinstance(value := data.get(key), str) and value]
    return own + _base_paths(data.get("installations", []))


def _walk(
    roots: list[Path], wanted: list[RemoteFile], cancelled: Cancelled, skip: Path | None
) -> list[Found]:
    names = {Path(file.target).name for file in wanted}
    found: list[Found] = []
    for root in roots:
        top = root / "models" if (root / "models").is_dir() else root
        for folder, directories, files in os.walk(top):
            _check(cancelled)
            directories[:] = [
                name for name in directories if skip is None or Path(folder, name) != skip
            ]
            for name in files:
                if name in names:
                    item = _found(Path(folder, name))
                    if item is not None:
                        found.append(item)
    return found


def _found(path: Path) -> Found | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return Found(path, stat.st_size, stat.st_mtime_ns)


def _digest(
    item: Found,
    entries: dict[str, object],
    cache: Path,
    on_bytes: Callable[[int], None],
    cancelled: Cancelled,
) -> str:
    entry = entries.get(str(item.path))
    if (
        isinstance(entry, dict)
        and entry.get("size") == item.size
        and entry.get("mtime_ns") == item.mtime_ns
        and isinstance(entry.get("sha256"), str)
    ):
        on_bytes(item.size)
        return entry["sha256"]
    digest = _sha256(item.path, on_bytes, cancelled)
    entries[str(item.path)] = {"size": item.size, "mtime_ns": item.mtime_ns, "sha256": digest}
    _save_cache(cache, entries)
    return digest


def _sha256(path: Path, on_bytes: Callable[[int], None], cancelled: Cancelled) -> str:
    digest = hashlib.sha256()
    done = 0
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK):
            _check(cancelled)
            digest.update(chunk)
            done += len(chunk)
            on_bytes(done)
    return digest.hexdigest()


def _check(cancelled: Cancelled) -> None:
    if cancelled():
        raise DownloadCancelled("Install cancelled while looking for models you already have.")


def _load_cache(cache: Path) -> dict[str, object]:
    try:
        data = json.loads(cache.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _save_cache(cache: Path, entries: dict[str, object]) -> None:
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache.with_name(cache.name + ".tmp")
        temporary.write_text(json.dumps(entries), encoding="utf-8")
        replace_file(temporary, cache)
    except OSError:
        return
