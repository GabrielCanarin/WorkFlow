# Builders for manifest values shared by the wf_create tests.
import hashlib
from functools import partial

from wf_create.core.manifest import RemoteFile, Tier
from wf_create.core.profiles import Profile

PLACEHOLDER_SHA256 = "a" * 64


def remote_file(  # noqa: PLR0913 - one keyword per field a test may want to pin
    file_id: str,
    data: bytes | None = None,
    *,
    url: str | None = None,
    target: str | None = None,
    size: int = 100,
    sha256: str = PLACEHOLDER_SHA256,
    tier: Tier = Tier.CORE,
    profiles: frozenset[Profile] = frozenset(Profile),
    pinned: bool = True,
) -> RemoteFile:
    if data is not None:
        size, sha256 = len(data), hashlib.sha256(data).hexdigest()
    if not pinned:
        size, sha256 = 0, ""
    return RemoteFile(
        id=file_id,
        url=f"https://example.org/{file_id}" if url is None else url,
        size=size,
        sha256=sha256,
        license="MIT",
        target=target or f"ComfyUI/models/vae/{file_id}.bin",
        profiles=profiles,
        tier=tier,
    )


extra_file = partial(remote_file, url="", tier=Tier.EXTRA)
