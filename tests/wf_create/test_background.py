import hashlib
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

from wf_create.core.engine_cli import EnginePaths
from wf_create.core.install_plan import InstallState, reuse_file
from wf_create.core.manifest import RemoteFile, Tier
from wf_create.core.profiles import Profile
from wf_create.runtime.background import BackgroundDownloads
from wf_create.runtime.fetch import DownloadCancelled, download
from wf_create.runtime.install_state import read_state, update_state

THREAD_NAME = "wf_create-background-downloads"


def remote(file_id: str, data: bytes, url: str = "") -> RemoteFile:
    return RemoteFile(
        id=file_id,
        url=url,
        size=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        license="MIT",
        target=f"ComfyUI/models/vae/{file_id}.bin",
        profiles=frozenset(Profile),
        tier=Tier.EXTRA,
    )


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
    assert not [thread for thread in threading.enumerate() if thread.name == THREAD_NAME]


def make(created, files, paths, fetch=download) -> BackgroundDownloads:
    queue = BackgroundDownloads(files, paths, fetch)
    created.append(queue)
    return queue


def serve(file_server, name: str, data: bytes) -> RemoteFile:
    return remote(name, data, file_server.add(f"/{name}.bin", data))


def wait_idle(queue: BackgroundDownloads, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while queue.snapshot().running:
        assert time.monotonic() < deadline, "the background downloads did not finish"
        time.sleep(0.01)


def test_background_downloads_continue_until_the_queue_is_empty(created, paths, file_server):
    first = serve(file_server, "a", b"alpha" * 100)
    second = serve(file_server, "b", b"bravo" * 200)
    queue = make(created, [first, second], paths)

    started = queue.start()
    wait_idle(queue)

    snapshot = queue.snapshot()
    assert started
    assert (paths.root / first.target).read_bytes() == b"alpha" * 100
    assert (paths.root / second.target).read_bytes() == b"bravo" * 200
    assert snapshot == replace(snapshot, running=False, current=None, error=None)
    assert snapshot.done_bytes == snapshot.total_bytes == first.size + second.size
    stored = read_state(paths)
    assert {"model:a", "model:b"} <= stored.done
    assert stored.downloaded == {first.target: first.sha256, second.target: second.sha256}


def test_background_downloads_skip_files_that_are_already_done(created, paths, file_server):
    reused = serve(file_server, "a", b"alpha" * 100)
    wanted = serve(file_server, "b", b"bravo" * 100)
    update_state(paths, lambda current: reuse_file(current, "a", "/data/a.bin"))
    queue = make(created, [reused, wanted], paths)

    queue.start()
    wait_idle(queue)

    assert not (paths.root / reused.target).exists()
    assert list(file_server.requests) == [{"Range": None}]
    assert read_state(paths).downloaded == {wanted.target: wanted.sha256}
    assert queue.snapshot().done_bytes == reused.size + wanted.size


class GatedFetch:
    def __init__(self) -> None:
        self.order: list[str] = []
        self.entered = threading.Event()
        self.release = threading.Event()

    def __call__(self, file, root, progress, cancelled) -> Path:
        self.order.append(file.id)
        if len(self.order) == 1:
            self.entered.set()
            assert self.release.wait(10.0)
        progress(file.size, file.size)
        return root / file.target


def test_background_downloads_follow_a_priority_change(created, paths):
    files = [remote(name, name.encode() * 10) for name in "abcd"]
    fetch = GatedFetch()
    queue = make(created, files, paths, fetch)
    queue.start()
    assert fetch.entered.wait(10.0)

    queue.prioritize(["d", "c"])
    fetch.release.set()
    wait_idle(queue)

    assert fetch.order == ["a", "d", "c", "b"]


def test_background_downloads_report_the_current_file_and_progress(created, paths):
    files = [remote("a", b"x" * 100), remote("b", b"y" * 50)]
    fetch = GatedFetch()
    queue = make(created, files, paths, fetch)

    queue.start()
    assert fetch.entered.wait(10.0)
    during = queue.snapshot()
    fetch.release.set()
    wait_idle(queue)

    assert during.running
    assert during.current == "a"
    assert during.total_bytes == 150
    assert during.done_bytes == 0
    assert queue.snapshot().done_bytes == 150


def test_background_downloads_stop_leaves_part_files_for_resume(created, paths, file_server):
    data = bytes(range(256)) * 12_000
    big = serve(file_server, "big", data)
    holder: list[BackgroundDownloads] = []

    def stopping(file, root, progress, cancelled) -> Path:
        def stop_at_first_chunk(done: int, total: int) -> None:
            progress(done, total)
            holder[0].stop()

        return download(file, root, stop_at_first_chunk, cancelled)

    queue = make(created, [big], paths, stopping)
    holder.append(queue)

    queue.start()
    wait_idle(queue)

    part = (paths.root / big.target).with_name("big.bin.part")
    stopped = queue.snapshot()
    kept = part.stat().st_size
    assert 0 < kept < len(data)
    assert not (paths.root / big.target).exists()
    assert "model:big" not in read_state(paths).done
    assert stopped.error is None
    assert stopped.done_bytes < stopped.total_bytes

    file_server.requests.clear()
    queue_again = make(created, [big], paths)
    queue_again.start()
    wait_idle(queue_again)

    assert (paths.root / big.target).read_bytes() == data
    assert not part.exists()
    assert file_server.requests[0]["Range"] == f"bytes={kept}-"


def test_background_downloads_stop_joins_the_thread(created, paths):
    fetch = GatedFetch()
    queue = make(created, [remote("a", b"x" * 10)], paths, fetch)
    queue.start()
    assert fetch.entered.wait(10.0)
    fetch.release.set()

    queue.stop()

    assert not any(thread.name == THREAD_NAME for thread in threading.enumerate())
    assert not queue.snapshot().running


def test_background_downloads_start_again_after_stop_continues_the_queue(created, paths):
    files = [remote("a", b"x" * 10), remote("b", b"y" * 10)]
    calls: list[str] = []
    cancel_first = threading.Event()

    def fetch(file, root, progress, cancelled) -> Path:
        calls.append(file.id)
        if file.id == "a" and not cancel_first.is_set():
            cancel_first.set()
            raise DownloadCancelled("a: download cancelled.")
        progress(file.size, file.size)
        return root / file.target

    queue = make(created, files, paths, fetch)
    queue.start()
    wait_idle(queue)
    first_pass = list(calls)

    queue.start()
    wait_idle(queue)

    assert first_pass == ["a"]
    assert calls == ["a", "a", "b"]
    assert queue.snapshot().error is None


def test_background_downloads_report_a_failed_download_and_stop(created, paths, file_server):
    missing = remote("a", b"alpha" * 10, file_server.base + "/missing.bin")
    later = serve(file_server, "b", b"bravo" * 10)
    queue = make(created, [missing, later], paths)

    queue.start()
    wait_idle(queue)

    snapshot = queue.snapshot()
    assert "HTTP 404" in snapshot.error
    assert not snapshot.running
    assert not (paths.root / later.target).exists()
    assert "model:a" not in read_state(paths).done


def test_background_downloads_start_refuses_when_nothing_is_left(created, paths):
    queue = make(created, [], paths)

    assert not queue.start()
    assert not queue.snapshot().running


def test_background_downloads_start_refuses_while_running(created, paths):
    fetch = GatedFetch()
    queue = make(created, [remote("a", b"x" * 10)], paths, fetch)
    queue.start()
    assert fetch.entered.wait(10.0)

    second = queue.start()
    fetch.release.set()
    wait_idle(queue)

    assert not second


def test_background_downloads_stop_without_start_is_harmless(created, paths):
    queue = make(created, [remote("a", b"x" * 10)], paths)

    queue.stop()

    assert not queue.snapshot().running


def test_background_state_is_shared_with_install_state(created, paths):
    update_state(paths, lambda current: InstallState(current.done | {"uv"}))
    fetch = GatedFetch()
    queue = make(created, [remote("a", b"x" * 10)], paths, fetch)
    queue.start()
    assert fetch.entered.wait(10.0)
    fetch.release.set()
    wait_idle(queue)

    assert read_state(paths).done == frozenset({"uv", "model:a"})
