# Engine removal: deletes only what the extension owns and reports what it kept.
import contextlib
import os
import shutil
import stat
from collections.abc import Callable, Collection, Iterator
from dataclasses import dataclass, replace
from pathlib import Path, PurePath, PureWindowsPath

from ..core.engine_cli import EnginePaths
from ..core.install_plan import InstallState
from ..core.updates import owned_paths
from .files import inside_real_root, temporary_path

# Folders that hold nothing but what the installer put there.
_WHOLLY_OURS = ("tools", "python", "venv", "downloads", "cache", "logs")
_PARTIAL_SUFFIXES = (".part", ".new", ".new.part")


@dataclass(frozen=True)
class RemovalReport:
    removed: tuple[str, ...] = ()
    kept: tuple[str, ...] = ()


def remove_engine(
    paths: EnginePaths,
    stored: InstallState,
    model_targets: list[str],
    nodes: Collection[str] = (),
) -> RemovalReport:
    root = paths.root
    if root.parent == root:
        raise ValueError(f"Refusing to remove the engine root {root}: it is not a folder of ours.")
    if not root.is_dir():
        return RemovalReport(kept=tuple(sorted(stored.reused.values())))

    if os.name == "nt":
        # uv's cache nests deeper than MAX_PATH; the \\?\ form lets Windows delete it.
        root = Path(extended_path(PureWindowsPath(root.absolute())))
        paths = replace(paths, root=root)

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
        if inside_real_root(path, real_root) and _delete_file(path):
            forget(path)

    for name in _WHOLLY_OURS:
        folder = root / name
        if os.path.lexists(folder) and _delete_tree(folder):
            forget(folder)

    _remove_engine_code(paths.comfyui, real_root, frozenset(nodes), forget)
    for file in (paths.state_file, temporary_path(paths.state_file), paths.extra_paths_file):
        if inside_real_root(file, real_root) and _delete_file(file):
            forget(file)

    _prune_empty(root, root, forget)
    kept = _kept(root, stored)
    return RemovalReport(tuple(sorted(removed)), tuple(sorted(kept)))


def extended_path(path: PurePath) -> PurePath:
    text = str(path)
    if text.startswith("\\\\?\\"):
        return path
    return type(path)("\\\\?\\" + text)


def summary(report: RemovalReport) -> str:
    kept = f" Kept {len(report.kept)} file(s) that are not ours." if report.kept else ""
    shown = ", ".join(report.kept[:3])
    more = f" and {len(report.kept) - 3} more" if len(report.kept) > 3 else ""
    detail = f" ({shown}{more})" if report.kept else ""
    return f"Engine removed: {len(report.removed)} item(s) deleted.{kept}{detail}"


def _delete_file(path: Path) -> bool:
    if not (path.is_file() or path.is_symlink()):
        return False
    try:
        path.unlink()
    except PermissionError:
        _make_writable(path)
        _make_writable(path.parent)
        path.unlink()
    return True


def _is_link(path: Path) -> bool:
    # Windows junctions are not symlinks, yet following one leaves the engine folder just the same.
    return path.is_symlink() or path.is_junction()


def _drop_link(path: Path) -> None:
    if path.is_symlink():
        path.unlink()
    else:
        path.rmdir()


def _delete_tree(folder: Path) -> bool:
    if _is_link(folder):
        _drop_link(folder)
        return True
    if not folder.is_dir():
        return False
    _drop_links(folder)
    shutil.rmtree(folder, onexc=_retry_writable)
    return not os.path.lexists(folder)


def _drop_links(folder: Path) -> None:
    # rmtree never follows links either; dropping them first keeps that guarantee explicit.
    with os.scandir(folder) as entries:
        children = sorted(entries, key=lambda entry: entry.name)
    for child in children:
        path = Path(child.path)
        if _is_link(path):
            _drop_link(path)
        elif child.is_dir(follow_symlinks=False):
            _drop_links(path)


def _retry_writable(function: Callable[[str], object], path: str, error: BaseException) -> None:
    if not isinstance(error, PermissionError):
        raise error
    _make_writable(Path(path))
    _make_writable(Path(path).parent)
    function(path)


def _make_writable(path: Path) -> None:
    # Windows marks installed files read-only; clear the bit before deleting.
    with contextlib.suppress(OSError):
        path.chmod(path.stat().st_mode | stat.S_IWRITE | stat.S_IEXEC)


def _ours(path: Path, models: Path, custom_nodes: Path, nodes: frozenset[str]) -> bool:
    if path.parent == custom_nodes:
        return path.name in nodes
    if models in path.parents:
        if _is_link(path):
            return False
        return path.is_dir() or path.name.startswith("put_")
    return True


def _remove_engine_code(
    comfyui: Path, real_root: Path, nodes: frozenset[str], forget: Callable[[Path], None]
) -> None:
    if not comfyui.is_dir() or _is_link(comfyui):
        return
    models, custom_nodes = comfyui / "models", comfyui / "custom_nodes"
    pending = [comfyui]
    while pending:
        for child in sorted(pending.pop().iterdir()):
            if not _ours(child, models, custom_nodes, nodes):
                continue
            if _is_link(child):
                _drop_link(child)
                forget(child)
            elif child.is_dir():
                pending.append(child)
            elif _delete_file(child):
                forget(child)
    _prune_empty(comfyui, real_root, forget)


def _prune_empty(top: Path, root: Path, forget: Callable[[Path], None]) -> None:
    if _is_link(top) or not top.is_dir():
        return
    for child in sorted(top.iterdir()):
        _prune_empty(child, root, forget)
    with contextlib.suppress(OSError):
        if not any(top.iterdir()):
            top.rmdir()
            if top != root:
                forget(top)


def _remaining(folder: Path) -> Iterator[Path]:
    for child in sorted(folder.iterdir()):
        if not _is_link(child) and child.is_dir():
            yield from _remaining(child)
        else:
            yield child


def _kept(root: Path, stored: InstallState) -> list[str]:
    kept = [path for path in stored.reused.values() if Path(path).exists()]
    if root.is_dir():
        kept += [path.relative_to(root).as_posix() for path in _remaining(root)]
    return kept
