# Resumable verified downloads and safe zip extraction (standard library only).
import hashlib
import http.client
import os
import shutil
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath

from ..core.downloads import Action, plan_download, safe_member
from ..core.manifest import RemoteFile
from .files import Cancelled, DownloadCancelled, hash_into, replace_file, sha256_file

Progress = Callable[[int, int], None]

_CHUNK = 1024 * 1024
_TIMEOUT_SECONDS = 60


class DownloadError(RuntimeError):
    pass


class DamagedArchiveError(DownloadError):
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
    source = target.with_name(target.name + ".url")

    action, offset = plan_download(_size(target), _size(partial), file.size)
    if action is Action.SKIP:
        if pinned and sha256_file(target, cancelled) == file.sha256:
            return target
        if not pinned and _read_source(source) == file.url:
            return target
        action, offset = plan_download(None, _size(partial), file.size)
    if action is Action.RESTART:
        partial.unlink(missing_ok=True)
        offset = 0

    if not pinned or offset < file.size:
        digest = _transfer(file, partial, offset, progress, cancelled, timeout)
    else:
        digest = sha256_file(partial, cancelled)
    if pinned:
        _verify(file, partial, digest)
    replace_file(partial, target)
    if not pinned:
        # A commit-pinned archive keeps its name when the pin moves; the URL tells the copies apart.
        source.write_text(file.url, encoding="utf-8")
    return target


def _read_source(source: Path) -> str | None:
    try:
        return source.read_text(encoding="utf-8")
    except OSError:
        return None


def extract(archive: Path, destination: Path) -> None:
    try:
        with zipfile.ZipFile(archive) as opened:
            plan = _plan_extraction(opened.infolist())
            for relative, info in plan:
                _write_member(destination.joinpath(*relative.parts), info, opened)
    except (zipfile.BadZipFile, EOFError) as error:
        raise DamagedArchiveError(f"Archive {archive} is damaged: {error}") from error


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


def _plan_extraction(infos: list[zipfile.ZipInfo]) -> list[tuple[PurePosixPath, zipfile.ZipInfo]]:
    plan = []
    for info in infos:
        relative = safe_member(info.filename)
        if relative is None:
            raise DownloadError(
                f"Unsafe archive entry {info.filename!r}: it escapes the target folder."
            )
        if relative.parts:
            plan.append((relative, info))
    return plan


def _write_member(path: Path, info: zipfile.ZipInfo, opened: zipfile.ZipFile) -> None:
    if info.is_dir():
        path.mkdir(parents=True, exist_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with opened.open(info) as source, path.open("wb") as output:
        shutil.copyfileobj(source, output)


def _size(path: Path) -> int | None:
    return path.stat().st_size if path.is_file() else None


def _verify(file: RemoteFile, partial: Path, digest: str) -> None:
    size = partial.stat().st_size
    if size < file.size:
        raise DownloadError(f"{file.id}: download ended at {size} of {file.size} bytes.")
    if size > file.size or digest != file.sha256:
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
) -> str:
    digest = hashlib.sha256()
    if offset:
        hash_into(digest.update, partial, cancelled)
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    request = urllib.request.Request(file.url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if offset and response.status != 206:
                offset = 0
                digest = hashlib.sha256()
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
                    digest.update(chunk)
                    done += len(chunk)
                    progress(done, total)
            if length is not None and done - offset < int(length):
                raise DownloadError(
                    f"{file.id}: download ended early at {done - offset} of {length} bytes."
                )
        return digest.hexdigest()
    except urllib.error.HTTPError as error:
        if error.code == 416:
            partial.unlink(missing_ok=True)
        raise DownloadError(f"{file.id}: HTTP {error.code} from {file.url}.") from error
    except (urllib.error.URLError, OSError, http.client.HTTPException) as error:
        raise DownloadError(f"{file.id}: download failed from {file.url}: {error}") from error
