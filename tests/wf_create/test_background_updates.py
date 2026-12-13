import hashlib
import threading
import time
from pathlib import Path

import pytest

from wf_create.core.engine_cli import EnginePaths
from wf_create.core.install_plan import record_download
from wf_create.core.manifest import RemoteFile, Tier
from wf_create.core.profiles import Profile
from wf_create.core.updates import UpdatePlan
from wf_create.runtime import background as background_module
from wf_create.runtime.background import BackgroundDownloads
from wf_create.runtime.install_state import read_state, update_state

THREAD_NAME = "wf_create-background-downloads"


def remote(file_id: str, data: bytes) -> RemoteFile:
    return RemoteFile(
        id=file_id,
        url="",
        size=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        license="MIT",
        target=f"ComfyUI/models/vae/{file_id}.bin",
        profiles=frozenset(Profile),
        tier=Tier.EXTRA,
    )


def wait_idle(queue: BackgroundDownloads, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while queue.snapshot().running:
        assert time.monotonic() < deadline, "the background downloads did not finish"
        time.sleep(0.01)


@pytest.fixture
def paths(tmp_path) -> EnginePaths:
    root = tmp_path / "engine"
    root.mkdir()
    return EnginePaths(root)


@pytest.fixture
def created():
    queues: list[BackgroundDownloads] = []
    yield queues
    for queue in queues:
        queue.stop()
    deadline = time.monotonic() + 5.0
    while any(thread.name == THREAD_NAME for thread in threading.enumerate()):
        assert time.monotonic() < deadline
        time.sleep(0.01)


def writes_new_copy(data: bytes):
    def fetch(file, root, progress, cancelled) -> Path:
        target = root / file.target
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        progress(file.size, file.size)
        return target

    return fetch


def update_queue(created, paths, file, fetch, **hooks):
    queue = BackgroundDownloads(
        [],
        paths,
        fetch,
        updates=UpdatePlan(download=(file,)),
        idle_poll=0.01,
        **hooks,
    )
    created.append(queue)
    return queue


def stored_old_copy(paths: EnginePaths, file) -> Path:
    old = paths.root / file.target
    old.parent.mkdir(parents=True, exist_ok=True)
    old.write_bytes(b"old")
    update_state(paths, lambda current: record_download(current, file.target, "0" * 64))
    return old


def test_an_update_unloads_the_models_before_it_swaps_the_file_in(created, paths):
    file = remote("a", b"new")
    old = stored_old_copy(paths, file)
    events: list[str] = []

    def unload() -> None:
        events.append(f"unload:{old.read_bytes().decode()}")

    queue = update_queue(created, paths, file, writes_new_copy(b"new"), unload=unload)

    queue.start()
    wait_idle(queue)

    assert events == ["unload:old"]
    assert old.read_bytes() == b"new"
    assert read_state(paths).downloaded[file.target] == file.sha256


def test_an_update_waits_and_retries_when_the_old_file_is_still_open(created, paths, monkeypatch):
    file = remote("a", b"new")
    old = stored_old_copy(paths, file)
    real_replace = Path.replace
    failures = [PermissionError("the engine still maps the model")]
    unloads: list[int] = []

    def replace(self, target):
        if self.name.endswith(".new") and failures:
            raise failures.pop()
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", replace)
    queue = update_queue(
        created, paths, file, writes_new_copy(b"new"), unload=lambda: unloads.append(1)
    )

    queue.start()
    wait_idle(queue)

    assert queue.snapshot().error is None
    assert len(unloads) == 2
    assert old.read_bytes() == b"new"
    assert not old.with_name(old.name + ".new").exists()


def test_a_paused_update_keeps_the_staged_copy_for_the_next_start(created, paths, monkeypatch):
    file = remote("a", b"new")
    old = stored_old_copy(paths, file)
    busy = threading.Event()
    busy.set()
    queue = update_queue(
        created, paths, file, writes_new_copy(b"new"), idle=lambda: not busy.is_set()
    )

    queue.start()
    deadline = time.monotonic() + 5.0
    while not old.with_name(old.name + ".new").exists():
        assert time.monotonic() < deadline
        time.sleep(0.01)
    queue.stop()
    wait_idle(queue)

    assert old.read_bytes() == b"old"
    assert old.with_name(old.name + ".new").read_bytes() == b"new"


def test_obsolete_files_are_deleted_only_inside_the_engine_folder(created, paths, tmp_path):
    precious = tmp_path / "precious"
    precious.mkdir()
    (precious / "old.bin").write_bytes(b"keep")
    (paths.root / "ComfyUI").mkdir()
    (paths.root / "ComfyUI" / "models").symlink_to(precious, target_is_directory=True)
    ours = paths.root / "ComfyUI" / "vae_old.bin"
    ours.write_bytes(b"ours")
    update_state(
        paths,
        lambda current: record_download(
            record_download(current, "ComfyUI/models/old.bin", ""), "ComfyUI/vae_old.bin", ""
        ),
    )
    queue = BackgroundDownloads(
        [],
        paths,
        updates=UpdatePlan(delete_after=("ComfyUI/models/old.bin", "ComfyUI/vae_old.bin")),
        idle_poll=0.01,
    )
    created.append(queue)

    queue.start()
    wait_idle(queue)

    assert (precious / "old.bin").read_bytes() == b"keep"
    assert not ours.exists()


def test_alive_is_true_while_the_worker_thread_runs(created, paths):
    release = threading.Event()
    entered = threading.Event()

    def blocked(file, root, progress, cancelled) -> Path:
        entered.set()
        release.wait(10.0)
        return root / file.target

    queue = BackgroundDownloads([remote("a", b"x" * 10)], paths, blocked)
    created.append(queue)
    assert not queue.alive()

    queue.start()
    assert entered.wait(10.0)

    assert queue.alive()
    release.set()
    wait_idle(queue)
    deadline = time.monotonic() + 5.0
    while queue.alive():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_stop_returns_before_a_blocked_worker_ends_and_alive_says_so(created, paths, monkeypatch):
    monkeypatch.setattr(background_module, "_JOIN_SECONDS", 0.05)
    release = threading.Event()
    entered = threading.Event()

    def blocked(file, root, progress, cancelled) -> Path:
        entered.set()
        release.wait(10.0)
        raise background_module.DownloadCancelled("stopped")

    queue = BackgroundDownloads([remote("a", b"x" * 10)], paths, blocked)
    created.append(queue)
    queue.start()
    assert entered.wait(10.0)

    queue.stop()

    assert queue.alive()
    assert not queue.start()
    release.set()
    wait_idle(queue)


def test_a_stopped_queue_writes_no_state_before_it_ends(created, paths):
    release = threading.Event()
    entered = threading.Event()

    def finishing_late(file, root, progress, cancelled) -> Path:
        entered.set()
        release.wait(10.0)
        target = root / file.target
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x" * 10)
        return target

    queue = BackgroundDownloads(
        [remote("a", b"x" * 10), remote("b", b"y" * 10)], paths, finishing_late
    )
    created.append(queue)
    queue.start()
    assert entered.wait(10.0)
    queue.stop()
    release.set()
    wait_idle(queue)
