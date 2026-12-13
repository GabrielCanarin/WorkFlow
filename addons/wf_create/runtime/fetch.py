# Resumable verified downloads and safe archive extraction (standard library only).
import hashlib
import http.client
import os
import shutil
import tarfile
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import IO

from ..core.downloads import Action, plan_download, safe_member
from ..core.manifest import RemoteFile
from .files import replace_file

Progress = Callable[[int, int], None]
Cancelled = Callable[[], bool]

_CHUNK = 1024 * 1024
_TIMEOUT_SECONDS = 60


class DownloadError(RuntimeError):
    pass


class DamagedArchiveError(DownloadError):
    pass


class DownloadCancelled(RuntimeError):  # noqa: N818 - a signal, not a failure
    pass


def download(
    file: RemoteFile,
    root: Path,
    progress: Progress,
    cancelled: Cancelled,
    timeout: float = _TIMEOUT_SECONDS,
) -> Path:
    target = root / file.target
    partial = target.with_name(target.name + ".part")
    target.parent.mkdir(parents=True, exist_ok=True)
    pinned = bool(file.sha256) or file.size != 0

    action, offset = plan_download(_size(target), _size(partial), file.size)
    if action is Action.SKIP:
        if not pinned or _sha256(target, cancelled) == file.sha256:
            return target
        action, offset = plan_download(None, _size(partial), file.size)
    if action is Action.RESTART:
        partial.unlink(missing_ok=True)
        offset = 0

    if not pinned or offset < file.size:
        _transfer(file, partial, offset, progress, cancelled, timeout)
    if pinned:
        _verify(file, partial, cancelled)
    replace_file(partial, target)
    return target


def extract(archive: Path, destination: Path) -> None:
    try:
        _extract(archive, destination)
    except (zipfile.BadZipFile, tarfile.TarError, EOFError) as error:
        raise DamagedArchiveError(f"Archive {archive} is damaged: {error}") from error


def _extract(archive: Path, destination: Path) -> None:
    name = archive.name.lower()
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive) as opened:
            members = [(info.filename, info.is_dir(), info) for info in opened.infolist()]
            plan = _plan_extraction(members)
            _write_members(destination, plan, opened.open)
    elif name.endswith((".tar.gz", ".tgz")):
        with tarfile.open(archive, "r:gz") as opened:
            members = [(info.name, info.isdir(), info) for info in opened.getmembers()]
            for _, _, info in members:
                if not (info.isdir() or info.isfile()):
                    raise DownloadError(f"Unsupported archive entry {info.name!r} in {archive}.")
            plan = _plan_extraction(members)
            _write_members(destination, plan, lambda info: _tar_stream(opened, info))
    else:
        raise DownloadError(f"Unsupported archive type: {archive.name}.")


def extract_file(archive: Path, name: str, destination: Path) -> Path:
    try:
        with zipfile.ZipFile(archive) as opened:
            if name not in opened.namelist():
                raise DownloadError(f"{name!r} is not in {archive.name}.")
            destination.parent.mkdir(parents=True, exist_ok=True)
            staged = destination.with_name(destination.name + ".new")
            with opened.open(name) as source, staged.open("wb") as output:
                shutil.copyfileobj(source, output)
    except zipfile.BadZipFile as error:
        raise DownloadError(f"{archive.name} is not a valid zip file: {error}") from error

    if os.name != "nt":
        staged.chmod(staged.stat().st_mode | 0o111)
    replace_file(staged, destination)
    return destination


def _plan_extraction(members: list) -> list:
    plan = []
    for name, is_dir, info in members:
        relative = safe_member(name)
        if relative is None:
            raise DownloadError(f"Unsafe archive entry {name!r}: it escapes the target folder.")
        if relative.parts:
            plan.append((relative, is_dir, info))
    return plan


def _write_members(destination: Path, plan: list, open_member: Callable) -> None:
    for relative, is_dir, info in plan:
        path = destination.joinpath(*relative.parts)
        if is_dir:
            path.mkdir(parents=True, exist_ok=True)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with open_member(info) as source, path.open("wb") as output:
            shutil.copyfileobj(source, output)


def _tar_stream(archive: tarfile.TarFile, info: tarfile.TarInfo) -> IO[bytes]:
    stream = archive.extractfile(info)
    if stream is None:
        raise DownloadError(f"Cannot read archive entry {info.name!r}.")
    return stream


def _size(path: Path) -> int | None:
    return path.stat().st_size if path.is_file() else None


def _sha256(path: Path, cancelled: Cancelled) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(_CHUNK):
            if cancelled():
                raise DownloadCancelled(f"{path.name}: download cancelled.")
            digest.update(chunk)
    return digest.hexdigest()


def _verify(file: RemoteFile, partial: Path, cancelled: Cancelled) -> None:
    size = partial.stat().st_size
    if size < file.size:
        raise DownloadError(f"{file.id}: download ended at {size} of {file.size} bytes.")
    if size > file.size or _sha256(partial, cancelled) != file.sha256:
        partial.unlink()
        raise DownloadError(
            f"{file.id}: SHA-256 or size does not match the manifest for {file.url}."
        )


def _transfer(  # noqa: PLR0913, PLR0917 - one download's file, partial, offset and hooks
    file: RemoteFile,
    partial: Path,
    offset: int,
    progress: Progress,
    cancelled: Cancelled,
    timeout: float,
) -> None:
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    request = urllib.request.Request(file.url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if offset and response.status != 206:
                offset = 0
            length = response.headers.get("Content-Length")
            total = file.size or offset + int(length or 0)
            with partial.open("ab" if offset else "wb") as output:
                done = offset
                while True:
                    if cancelled():
                        raise DownloadCancelled(f"{file.id}: download cancelled.")
                    chunk = response.read(_CHUNK)
                    if not chunk:
                        break
                    output.write(chunk)
                    done += len(chunk)
                    progress(done, total)
            if length is not None and done - offset < int(length):
                raise DownloadError(
                    f"{file.id}: download ended early at {done - offset} of {length} bytes."
                )
    except urllib.error.HTTPError as error:
        if error.code == 416:
            partial.unlink(missing_ok=True)
        raise DownloadError(f"{file.id}: HTTP {error.code} from {file.url}.") from error
    except (urllib.error.URLError, OSError, http.client.HTTPException) as error:
        raise DownloadError(f"{file.id}: download failed from {file.url}: {error}") from error
