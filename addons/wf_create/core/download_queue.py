# Download queue: core files first, then the rest, with priority changes.
from .install_plan import install_steps, model_step
from .manifest import CORE_TIERS, EngineManifest, RemoteFile, Tier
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


def core_ready(manifest: EngineManifest, profile: Profile, done: frozenset[str]) -> bool:
    if not manifest.uv:
        return False
    # Step ids do not depend on the platform; any uv entry yields the same remaining steps.
    platform = next(iter(manifest.uv))
    return not install_steps(manifest, profile, platform, done, CORE_TIERS)


def queued_files(
    manifest: EngineManifest, profile: Profile, done: frozenset[str]
) -> list[RemoteFile]:
    return [
        model
        for model in manifest.models
        if profile in model.profiles and model_step(model.id) not in done
    ]
