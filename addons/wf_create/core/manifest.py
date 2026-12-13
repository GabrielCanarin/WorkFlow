# Engine manifest: pinned files (uv, ComfyUI, nodes, models) with hashes, per GPU profile.
import re
import tomllib
from dataclasses import dataclass
from enum import StrEnum
from pathlib import PurePosixPath, PureWindowsPath
from urllib.parse import urlparse

from .profiles import Profile

_SHA256 = re.compile(r"[0-9a-f]{64}")
_COMMIT_ARCHIVE = re.compile(r"https://codeload\.github\.com/[^/]+/[^/]+/zip/[0-9a-f]{40}")


class Tier(StrEnum):
    CORE = "CORE"
    EXTRA = "EXTRA"


CORE_TIERS = frozenset({Tier.CORE})


@dataclass(frozen=True)
class RemoteFile:
    id: str
    url: str
    size: int
    sha256: str
    license: str
    target: str
    profiles: frozenset[Profile]
    tier: Tier


@dataclass(frozen=True)
class CustomNode:
    id: str
    archive: RemoteFile
    requirements: bool


@dataclass(frozen=True)
class EngineManifest:
    uv: dict[str, RemoteFile]
    python: str
    torch_index: str
    torch_packages: tuple[str, ...]
    comfyui: RemoteFile
    nodes: tuple[CustomNode, ...]
    models: tuple[RemoteFile, ...]


class ManifestError(ValueError):
    pass


def load_manifest(text: str) -> EngineManifest:
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise ManifestError(f"Engine manifest is not valid TOML: {error}") from error

    try:
        engine = data["engine"]
        uv_section = data["uv"]
        comfyui_section = data["comfyui"]
        manifest = EngineManifest(
            uv={
                platform: _remote_file(f"uv-{platform}", entry, all_profiles=True)
                for platform, entry in uv_section.items()
            },
            python=_text(engine, "python", "engine"),
            torch_index=_https(_text(engine, "torch_index", "engine"), "engine"),
            torch_packages=_text_list(engine, "torch_packages", "engine"),
            comfyui=_remote_file("comfyui", comfyui_section, all_profiles=True),
            nodes=tuple(_node(entry) for entry in data.get("nodes", [])),
            models=tuple(_remote_file(None, entry) for entry in data.get("models", [])),
        )
    except KeyError as error:
        raise ManifestError(f"Engine manifest is missing the key {error}.") from error
    _check_unique_targets(manifest)
    return manifest


def files_for(
    manifest: EngineManifest,
    profile: Profile,
    platform: str,
    tiers: frozenset[Tier] = frozenset(Tier),
) -> list[RemoteFile]:
    if platform not in manifest.uv:
        raise ManifestError(f"No uv build for platform {platform!r}.")

    files = [manifest.uv[platform], manifest.comfyui]
    files.extend(node.archive for node in manifest.nodes)
    files.extend(
        model for model in manifest.models if profile in model.profiles and model.tier in tiers
    )
    return sorted(files, key=lambda file: file.tier is Tier.EXTRA)


def bytes_needed(files: list[RemoteFile], present: dict[str, int]) -> int:
    return sum(max(file.size - present.get(file.target, 0), 0) for file in files)


def _node(entry: dict) -> CustomNode:
    node_id = _text(entry, "id", "nodes")
    return CustomNode(
        id=node_id,
        archive=_remote_file(node_id, entry, all_profiles=True),
        requirements=bool(entry.get("requirements", False)),
    )


def _remote_file(file_id: str | None, entry: dict, all_profiles: bool = False) -> RemoteFile:
    file_id = file_id or _text(entry, "id", "models")
    url = _https(_text(entry, "url", file_id), file_id)
    size = entry["size"]
    sha256 = entry["sha256"]
    _check_integrity(file_id, url, size, sha256)
    return RemoteFile(
        id=file_id,
        url=url,
        size=size,
        sha256=sha256,
        license=_text(entry, "license", file_id),
        target=_target(_text(entry, "target", file_id), file_id),
        profiles=frozenset(Profile) if all_profiles else _profiles(entry, file_id),
        tier=Tier.CORE if all_profiles else _tier(entry, file_id),
    )


def _check_integrity(file_id: str, url: str, size: object, sha256: object) -> None:
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        raise ManifestError(f"{file_id}: size must be a whole number of bytes, got {size!r}.")
    if not isinstance(sha256, str):
        raise ManifestError(f"{file_id}: sha256 must be text, got {sha256!r}.")

    if _COMMIT_ARCHIVE.fullmatch(url) and size == 0 and sha256 == "":
        return
    if size == 0:
        raise ManifestError(f"{file_id}: size must be positive for {url}.")
    if not _SHA256.fullmatch(sha256):
        raise ManifestError(
            f"{file_id}: sha256 must be 64 lowercase hex characters, got {sha256!r}."
        )


def _text_list(section: dict, key: str, owner: str) -> tuple[str, ...]:
    value = section[key]
    if not isinstance(value, list) or not value or not all(isinstance(v, str) for v in value):
        raise ManifestError(f"{owner}: {key} must be a non-empty list of text, got {value!r}.")
    return tuple(value)


def _check_unique_targets(manifest: EngineManifest) -> None:
    files = [*manifest.uv.values(), manifest.comfyui]
    files += [node.archive for node in manifest.nodes] + list(manifest.models)
    seen: dict[str, str] = {}
    for file in files:
        if file.target in seen and seen[file.target] != file.id:
            raise ManifestError(
                f"{file.id}: target {file.target!r} is also used by {seen[file.target]}."
            )
        seen[file.target] = file.id


def _https(url: str, owner: str) -> str:
    if urlparse(url).scheme != "https":
        raise ManifestError(f"{owner}: url must use https, got {url!r}.")
    return url


def _text(entry: dict, key: str, owner: str) -> str:
    value = entry[key]
    if not isinstance(value, str) or not value:
        raise ManifestError(f"{owner}: {key} must be non-empty text, got {value!r}.")
    return value


def inside_root(target: str) -> bool:
    posix = PurePosixPath(target)
    windows = PureWindowsPath(target)
    return not (
        posix.is_absolute()
        or windows.is_absolute()
        or windows.drive
        or ".." in posix.parts + windows.parts
    )


def _target(target: str, file_id: str) -> str:
    if not inside_root(target):
        raise ManifestError(f"{file_id}: target must stay inside the engine root, got {target!r}.")
    return target


def _profiles(entry: dict, file_id: str) -> frozenset[Profile]:
    names = entry["profiles"]
    try:
        return frozenset(Profile(name) for name in names)
    except ValueError as error:
        raise ManifestError(f"{file_id}: unknown profile in {names!r}.") from error


def _tier(entry: dict, file_id: str) -> Tier:
    try:
        return Tier(entry["tier"])
    except ValueError as error:
        raise ManifestError(f"{file_id}: unknown tier {entry['tier']!r}.") from error
