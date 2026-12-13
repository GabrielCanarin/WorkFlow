# Engine removal: deletes only what the extension owns and reports what it kept.
import contextlib
import os
import shutil
import stat
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..core.engine_cli import EnginePaths
from ..core.install_plan import InstallState
from ..core.updates import owned_paths

# Folders that hold nothing but what the installer put there.
_WHOLLY_OURS = ("tools", "python", "venv", "downloads", "cache", "logs")
_PARTIAL_SUFFIXES = (".part", ".new")


@dataclass(frozen=True)
class RemovalReport:
    removed: tuple[str, ...] = ()
    kept: tuple[str, ...] = ()


def remove_engine(
    paths: EnginePaths, stored: InstallState, model_targets: list[str]
) -> RemovalReport:
    root = paths.root
    if root.parent == root:
        raise ValueError(f"Refusing to remove the engine root {root}: it is not a folder of ours.")
    if not root.is_dir():
        return RemovalReport(kept=tuple(sorted(stored.reused.values())))

    removed: list[str] = []
    real_root = Path(os.path.realpath(root))

    def forget(path: Path) -> None:
        removed.append(path.relative_to(root).as_posix())

    owned = owned_paths(stored.downloaded, root)
    leftovers = [
        path.with_name(path.name + suffix)
        for path in [*owned, *owned_paths(dict.fromkeys(model_targets, ""), root)]
        for suffix in _PARTIAL_SUFFIXES
    ]
    for path in dict.fromkeys([*owned, *leftovers]):
        if _inside(path, real_root) and _delete_file(path):
            forget(path)

    for name in _WHOLLY_OURS:
        folder = root / name
        if os.path.lexists(folder) and _delete_folder(folder):
            forget(folder)

    _remove_engine_code(paths.comfyui, root, forget)
    for file in (paths.state_file, _temporary(paths.state_file), paths.extra_paths_file):
        if _delete_file(file):
            forget(file)

    _prune_empty(root, root, forget)
    kept = _kept(root, stored)
    return RemovalReport(tuple(sorted(removed)), tuple(sorted(kept)))


def summary(report: RemovalReport) -> str:
    kept = f" Kept {len(report.kept)} file(s) that are not ours." if report.kept else ""
    shown = ", ".join(report.kept[:3])
    more = f" and {len(report.kept) - 3} more" if len(report.kept) > 3 else ""
    detail = f" ({shown}{more})" if report.kept else ""
    return f"Engine removed: {len(report.removed)} item(s) deleted.{kept}{detail}"


def _temporary(state_file: Path) -> Path:
    return state_file.with_name(state_file.name + ".tmp")


def _inside(path: Path, real_root: Path) -> bool:
    return Path(os.path.realpath(path.parent)).is_relative_to(real_root)


def _delete_file(path: Path) -> bool:
    if not (path.is_file() or path.is_symlink()):
        return False
    try:
        path.unlink()
    except PermissionError:
        _make_writable(path)
        path.unlink()
    return True


def _delete_folder(folder: Path) -> bool:
    if folder.is_symlink():
        folder.unlink()
        return True
    if not folder.is_dir():
        return False
    shutil.rmtree(folder, onexc=_retry_writable)
    return True


def _retry_writable(function: Callable, path: str, error: BaseException) -> None:
    # Windows marks installed files read-only; clear the bit and try the same call again.
    target = Path(path)
    _make_writable(target)
    _make_writable(target.parent)
    function(path)


def _make_writable(path: Path) -> None:
    with contextlib.suppress(OSError):
        path.chmod(path.stat().st_mode | stat.S_IWRITE | stat.S_IEXEC)


def _remove_engine_code(comfyui: Path, root: Path, forget: Callable[[Path], None]) -> None:
    if not comfyui.is_dir() or comfyui.is_symlink():
        return
    models = comfyui / "models"
    for current, folders, files in os.walk(comfyui, topdown=False):
        folder = Path(current)
        inside_models = folder == models or models in folder.parents
        for name in files:
            file = folder / name
            if inside_models and not name.startswith("put_"):
                continue
            if _delete_file(file):
                forget(file)
        for name in folders:
            link = folder / name
            if link.is_symlink() and not inside_models:
                link.unlink()
                forget(link)
    _prune_empty(comfyui, root, forget)


def _prune_empty(top: Path, root: Path, forget: Callable[[Path], None]) -> None:
    for current, _, _ in os.walk(top, topdown=False):
        folder = Path(current)
        if folder.is_symlink():
            continue
        with contextlib.suppress(OSError):
            if not any(folder.iterdir()):
                folder.rmdir()
                if folder != root:
                    forget(folder)


def _kept(root: Path, stored: InstallState) -> list[str]:
    kept = [path for path in stored.reused.values() if Path(path).exists()]
    if root.is_dir():
        kept += [
            path.relative_to(root).as_posix()
            for path in root.rglob("*")
            if path.is_file() or path.is_symlink()
        ]
    return kept
