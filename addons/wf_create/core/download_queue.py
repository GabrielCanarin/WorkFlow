# Download queue: core files first, then the rest, with priority changes.
from .install_plan import install_steps
from .manifest import EngineManifest, RemoteFile, Tier
from .profiles import Profile


class DownloadQueue:
    def __init__(self, files: list[RemoteFile]) -> None:
        self._files = sorted(files, key=lambda file: file.tier is Tier.EXTRA)
        self._finished: set[str] = set()

    def next(self) -> RemoteFile | None:
        return next((file for file in self._files if file.id not in self._finished), None)

    def prioritize(self, ids: list[str]) -> None:
        by_id = {file.id: file for file in self._files}
        front = [by_id[file_id] for file_id in dict.fromkeys(ids) if file_id in by_id]
        chosen = {file.id for file in front}
        self._files = front + [file for file in self._files if file.id not in chosen]

    def done(self, file_id: str) -> None:
        self._finished.add(file_id)

    def remaining_bytes(self, ids: list[str] | None = None) -> int:
        return sum(
            file.size
            for file in self._files
            if file.id not in self._finished and (ids is None or file.id in ids)
        )


def core_ready(manifest: EngineManifest, profile: Profile, done: frozenset[str]) -> bool:
    if not manifest.uv:
        return False
    # Step ids do not depend on the platform; any uv entry yields the same remaining steps.
    platform = next(iter(manifest.uv))
    return not install_steps(manifest, profile, platform, done, frozenset({Tier.CORE}))


def queued_files(
    manifest: EngineManifest, profile: Profile, done: frozenset[str]
) -> list[RemoteFile]:
    return [
        model
        for model in manifest.models
        if profile in model.profiles and f"model:{model.id}" not in done
    ]
