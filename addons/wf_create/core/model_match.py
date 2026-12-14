# Matching model files found on the machine against the manifest, and the YAML that exposes them.
from dataclasses import dataclass
from pathlib import Path, PurePath, PurePosixPath

from .manifest import RemoteFile


@dataclass(frozen=True)
class Found:
    path: Path
    size: int
    mtime_ns: int


def candidates(wanted: list[RemoteFile], found: list[Found]) -> dict[str, list[Found]]:
    result: dict[str, list[Found]] = {}
    for file in wanted:
        tail = _kind_subpath(file.target)
        matches = [
            item
            for item in found
            if item.size == file.size and item.path.parts[-len(tail) :] == tail
        ]
        if matches:
            result[file.id] = matches
    return result


def _kind_subpath(target: str) -> tuple[str, ...]:
    # The part of a target below its model kind folder, which is how ComfyUI names the file.
    parts = PurePosixPath(target).parts
    if "models" not in parts[:-2]:
        return parts[-1:]
    return parts[parts.index("models") + 2 :]


def model_kind(target: str) -> str:
    parts = PurePosixPath(target).parts
    return parts[parts.index("models") + 1]


def extra_model_paths_yaml(reused: dict[str, PurePath], targets: dict[str, str]) -> str:
    folders: dict[str, list[str]] = {}
    for file_id, path in sorted(reused.items()):
        target = targets.get(file_id)
        if target is None or "models" not in PurePosixPath(target).parts[:-2]:
            continue
        parent = path.parents[len(_kind_subpath(target)) - 1].as_posix()
        listed = folders.setdefault(model_kind(target), [])
        if parent not in listed:
            listed.append(parent)
    if not folders:
        return ""

    # ComfyUI reads a newline-separated list under one key, relative to no base path.
    lines = ["wf_create_reuse:"]
    for kind in sorted(folders):
        lines.append(f"    {kind}: |")
        lines += [f"        {folder}" for folder in sorted(folders[kind])]
    return "\n".join(lines) + "\n"
