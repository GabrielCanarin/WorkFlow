import hashlib
import json
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

from wf_create.core.engine_cli import EnginePaths
from wf_create.core.install_plan import InstallState, dump_state, load_state, record_download
from wf_create.core.manifest import CustomNode, EngineManifest, RemoteFile, Tier
from wf_create.core.profiles import Profile
from wf_create.core.updates import (
    UpdatePlan,
    adopt_manifest_hashes,
    adopt_pins,
    engine_pins,
    owned_paths,
    plan_update,
    reconcile_pins,
    stale_steps,
)
from wf_create.runtime.background import BackgroundDownloads
from wf_create.runtime.fetch import download
from wf_create.runtime.install_state import read_state, update_state

THREAD_NAME = "wf_create-background-downloads"
OLD = "1" * 64
NEW = "2" * 64


def model(file_id: str, sha256: str = NEW, target: str | None = None, **fields) -> RemoteFile:
    return RemoteFile(
        id=file_id,
        url=f"https://example.org/{file_id}",
        size=100,
        sha256=sha256,
        license="MIT",
        target=target or f"ComfyUI/models/vae/{file_id}.bin",
        profiles=fields.get("profiles", frozenset(Profile)),
        tier=Tier.CORE,
    )


def manifest_of(*models: RemoteFile, python: str = "3.13", torch: str = "torch==2.11.0"):
    return EngineManifest(
        uv={"linux-x86_64": model("uv", target="downloads/uv.whl")},
        python=python,
        torch_index="https://example.org/whl",
        torch_packages=(torch,),
        comfyui=model("comfyui", target="downloads/comfyui.zip"),
        nodes=(CustomNode("node", model("node", target="downloads/node.zip"), True),),
        models=models,
    )


def test_plan_update_downloads_changed_files_and_deletes_old_ones_after():
    renamed = model("shape", target="ComfyUI/models/vae/shape_v2.bin")
    changed = model("texture", NEW)
    manifest = manifest_of(renamed, changed)
    downloaded = {"ComfyUI/models/vae/shape_v1.bin": OLD, changed.target: OLD}

    plan = plan_update(manifest, Profile.LIGHT, downloaded, {})

    assert [file.id for file in plan.download] == ["shape", "texture"]
    assert plan.delete_after == ("ComfyUI/models/vae/shape_v1.bin",)


def test_plan_update_never_deletes_reused_files():
    mine = model("shape", target="ComfyUI/models/vae/shape_v2.bin")
    manifest = manifest_of(mine)
    downloaded = {"ComfyUI/models/vae/shape_v1.bin": OLD}

    plan = plan_update(manifest, Profile.LIGHT, downloaded, {"shape": Path("/data/shape_v1.bin")})

    assert plan == UpdatePlan()


def test_plan_update_with_no_changes_is_empty():
    current = model("shape")
    manifest = manifest_of(current)

    plan = plan_update(manifest, Profile.LIGHT, {current.target: current.sha256}, {})

    assert plan == UpdatePlan()


def test_plan_update_treats_an_unknown_hash_as_changed():
    current = model("shape")

    plan = plan_update(manifest_of(current), Profile.LIGHT, {current.target: ""}, {})

    assert plan.download == (current,)


def test_plan_update_ignores_files_of_other_profiles():
    other = model("shape", profiles=frozenset({Profile.STRONG}))

    plan = plan_update(manifest_of(other), Profile.LIGHT, {other.target: OLD}, {})

    assert plan == UpdatePlan()


def test_plan_update_removes_an_old_file_whose_replacement_already_arrived():
    current = model("shape", target="ComfyUI/models/vae/shape_v2.bin")
    downloaded = {current.target: current.sha256, "ComfyUI/models/vae/shape_v1.bin": OLD}

    plan = plan_update(manifest_of(current), Profile.LIGHT, downloaded, {})

    assert plan.download == ()
    assert plan.delete_after == ("ComfyUI/models/vae/shape_v1.bin",)


def test_plan_update_keeps_an_old_file_with_no_replacement_in_its_folder():
    current = model("shape", target="ComfyUI/models/clip/shape.bin")
    downloaded = {current.target: current.sha256, "ComfyUI/models/vae/other.bin": OLD}

    plan = plan_update(manifest_of(current), Profile.LIGHT, downloaded, {})

    assert plan.delete_after == ()


def test_owned_paths_lists_downloaded_targets_under_the_root(tmp_path):
    downloaded = {"ComfyUI/models/vae/a.bin": OLD, "downloads/b.zip": ""}

    paths = owned_paths(downloaded, tmp_path)

    assert paths == [tmp_path / "ComfyUI/models/vae/a.bin", tmp_path / "downloads/b.zip"]


@pytest.mark.parametrize(
    "target", ["../outside.bin", "/etc/passwd", "C:/Windows/x.bin", "a/../../b"]
)
def test_owned_paths_never_leaves_the_root(tmp_path, target):
    assert owned_paths({target: OLD}, tmp_path) == []


def test_adopt_manifest_hashes_fills_unknown_hashes_when_the_size_matches():
    current = model("shape")
    unknown = {current.target: "", "ComfyUI/models/vae/gone.bin": ""}
    sizes = {current.target: current.size, "ComfyUI/models/vae/gone.bin": 5}

    adopted = adopt_manifest_hashes(unknown, manifest_of(current), sizes)

    assert adopted == {current.target: current.sha256, "ComfyUI/models/vae/gone.bin": ""}


def test_adopt_manifest_hashes_leaves_a_file_of_another_size_unknown():
    current = model("shape")

    adopted = adopt_manifest_hashes({current.target: ""}, manifest_of(current), {current.target: 7})

    assert adopted == {current.target: ""}


def test_adopt_manifest_hashes_keeps_known_hashes():
    current = model("shape")

    adopted = adopt_manifest_hashes(
        {current.target: OLD}, manifest_of(current), {current.target: current.size}
    )

    assert adopted == {current.target: OLD}


def test_load_state_migrates_the_list_of_downloaded_targets_to_unknown_hashes():
    text = json.dumps(
        {"version": 2, "done": ["uv"], "reused": {}, "downloaded": ["a/b.bin"], "profile": "LIGHT"}
    )

    assert load_state(text).downloaded == {"a/b.bin": ""}


def test_state_round_trips_downloaded_hashes_and_pins():
    state = record_download(InstallState(frozenset({"uv"}), pins={"python": "3.13"}), "a/b", OLD)

    assert load_state(dump_state(state)) == state
    assert json.loads(dump_state(state))["version"] == 3


@pytest.mark.parametrize("field", ["downloaded", "pins"])
def test_load_state_with_a_malformed_version_3_map_starts_over(field):
    data = {"version": 3, "done": [], "reused": {}, "downloaded": {}, "pins": {}, "profile": ""}
    data[field] = ["x"]

    assert load_state(json.dumps(data)) == InstallState()


def test_engine_pins_cover_uv_python_torch_comfyui_and_every_node():
    pins = engine_pins(manifest_of(), "linux-x86_64")

    assert set(pins) == {"uv", "python", "torch", "comfyui", "node:node"}
    assert pins["python"] == "3.13"


def test_stale_steps_name_the_steps_behind_every_changed_pin():
    old = engine_pins(manifest_of(), "linux-x86_64")
    new = engine_pins(manifest_of(python="3.14", torch="torch==2.12.0"), "linux-x86_64")

    assert stale_steps(new, old) == {
        "python",
        "venv",
        "torch",
        "comfyui-requirements",
    }


def test_stale_steps_follow_a_changed_comfyui_and_a_changed_node():
    old = engine_pins(manifest_of(), "linux-x86_64")
    changed = replace(manifest_of(), comfyui=model("comfyui", OLD, target="downloads/c2.zip"))
    node = CustomNode("node", model("node", OLD, target="downloads/n2.zip"), True)

    assert stale_steps(engine_pins(changed, "linux-x86_64"), old) == {
        "comfyui",
        "comfyui-requirements",
    }
    assert stale_steps(engine_pins(replace(manifest_of(), nodes=(node,)), "linux-x86_64"), old) == {
        "node:node",
        "node-requirements:node",
    }


def test_stale_steps_ignore_pins_that_were_never_recorded():
    assert stale_steps(engine_pins(manifest_of(), "linux-x86_64"), {}) == frozenset()


def test_reconcile_pins_unfinishes_the_changed_steps_and_keeps_the_rest():
    old = engine_pins(manifest_of(), "linux-x86_64")
    new = engine_pins(manifest_of(torch="torch==2.12.0"), "linux-x86_64")
    done = frozenset({"uv", "python", "venv", "torch", "comfyui", "comfyui-requirements"})
    state = InstallState(done, pins=old)

    reconciled = reconcile_pins(state, new)

    assert reconciled.done == {"uv", "python", "venv", "comfyui"}
    assert reconciled.pins == old


def test_reconcile_pins_adopts_the_shipped_pins_of_finished_steps_without_a_record():
    shipped = engine_pins(manifest_of(), "linux-x86_64")
    state = InstallState(frozenset({"uv", "python"}))

    reconciled = reconcile_pins(state, shipped)

    assert reconciled.done == {"uv", "python"}
    assert reconciled.pins == {"uv": shipped["uv"], "python": shipped["python"]}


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


def served(file_server, name: str, data: bytes, target: str | None = None) -> RemoteFile:
    return RemoteFile(
        id=name,
        url=file_server.add(f"/{name}.bin", data),
        size=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        license="MIT",
        target=target or f"ComfyUI/models/vae/{name}.bin",
        profiles=frozenset(Profile),
        tier=Tier.CORE,
    )


def make(created, paths, plan, idle=lambda: True, fetch=download) -> BackgroundDownloads:
    queue = BackgroundDownloads([], paths, fetch, plan, idle, idle_poll=0.01)
    created.append(queue)
    return queue


def wait_finished(queue: BackgroundDownloads, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while queue.snapshot().running:
        assert time.monotonic() < deadline, "the background queue did not finish"
        time.sleep(0.01)


def own(paths: EnginePaths, file: RemoteFile, data: bytes, sha256: str = OLD) -> Path:
    path = paths.root / file.target
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    update_state(paths, lambda current: record_download(current, file.target, sha256))
    return path


def test_update_replaces_the_old_file_once_the_new_one_is_verified(created, paths, file_server):
    file = served(file_server, "shape", b"new" * 50)
    old = own(paths, file, b"old" * 50)
    queue = make(created, paths, UpdatePlan(download=(file,)))

    started = queue.start()
    wait_finished(queue)

    assert started
    assert old.read_bytes() == b"new" * 50
    assert not old.with_name(old.name + ".new").exists()
    assert read_state(paths).downloaded == {file.target: file.sha256}
    assert queue.snapshot().error is None


def test_update_waits_until_engine_is_idle_before_replacing(created, paths, file_server):
    file = served(file_server, "shape", b"new" * 50)
    old = own(paths, file, b"old" * 50)
    busy = threading.Event()
    busy.set()
    queue = make(created, paths, UpdatePlan(download=(file,)), idle=lambda: not busy.is_set())

    queue.start()
    deadline = time.monotonic() + 10
    staged = old.with_name(old.name + ".new")
    while not staged.exists():
        assert time.monotonic() < deadline
        time.sleep(0.01)
    time.sleep(0.2)

    assert old.read_bytes() == b"old" * 50
    assert queue.snapshot().running
    busy.clear()
    wait_finished(queue)
    assert old.read_bytes() == b"new" * 50


def test_update_stopped_while_waiting_leaves_the_old_file_and_the_staged_one(
    created, paths, file_server
):
    file = served(file_server, "shape", b"new" * 50)
    old = own(paths, file, b"old" * 50)
    queue = make(created, paths, UpdatePlan(download=(file,)), idle=lambda: False)
    queue.start()
    staged = old.with_name(old.name + ".new")
    deadline = time.monotonic() + 10
    while not staged.exists():
        assert time.monotonic() < deadline
        time.sleep(0.01)

    queue.stop()

    assert old.read_bytes() == b"old" * 50
    assert staged.read_bytes() == b"new" * 50
    assert read_state(paths).downloaded == {file.target: OLD}


def test_update_after_a_stop_verifies_the_staged_file_again_before_using_it(
    created, paths, file_server
):
    file = served(file_server, "shape", b"new" * 50)
    old = own(paths, file, b"old" * 50)
    staged = old.with_name(old.name + ".new")
    staged.write_bytes(b"x" * 150)
    queue = make(created, paths, UpdatePlan(download=(file,)))

    queue.start()
    wait_finished(queue)

    assert old.read_bytes() == b"new" * 50
    assert len(file_server.requests) == 1


def test_interrupted_update_keeps_the_old_file(created, paths, file_server):
    file = served(file_server, "shape", b"new" * 50)
    broken = replace(file, sha256="0" * 64)
    old = own(paths, file, b"old" * 50)
    queue = make(created, paths, UpdatePlan(download=(broken,)))

    queue.start()
    wait_finished(queue)

    assert old.read_bytes() == b"old" * 50
    assert read_state(paths).downloaded == {file.target: OLD}
    assert "SHA-256" in (queue.snapshot().error or "")
    assert not old.with_name(old.name + ".new").exists()


def test_update_deletes_the_old_name_only_after_the_new_file_is_in_place(
    created, paths, file_server
):
    file = served(file_server, "shape", b"new" * 50, target="ComfyUI/models/vae/shape_v2.bin")
    stale = replace(file, target="ComfyUI/models/vae/shape_v1.bin")
    old = own(paths, stale, b"old" * 50)
    seen: list[bool] = []

    def fetch(item, root, progress, cancelled):
        seen.append(old.exists())
        return download(item, root, progress, cancelled)

    queue = make(created, paths, UpdatePlan((file,), (stale.target,)), fetch=fetch)

    queue.start()
    wait_finished(queue)

    assert seen == [True]
    assert not old.exists()
    assert (paths.root / file.target).read_bytes() == b"new" * 50
    assert read_state(paths).downloaded == {file.target: file.sha256}


def test_update_keeps_the_old_name_when_the_download_fails(created, paths, file_server):
    file = served(file_server, "shape", b"new" * 50, target="ComfyUI/models/vae/shape_v2.bin")
    stale = replace(file, target="ComfyUI/models/vae/shape_v1.bin")
    old = own(paths, stale, b"old" * 50)
    broken = replace(file, sha256="0" * 64)
    queue = make(created, paths, UpdatePlan((broken,), (stale.target,)))

    queue.start()
    wait_finished(queue)

    assert old.read_bytes() == b"old" * 50
    assert read_state(paths).downloaded == {stale.target: OLD}


def test_update_deletes_nothing_the_state_does_not_list(created, paths):
    stranger = paths.root / "ComfyUI/models/vae/mine.bin"
    stranger.parent.mkdir(parents=True)
    stranger.write_bytes(b"user file")
    queue = make(created, paths, UpdatePlan((), ("ComfyUI/models/vae/mine.bin",)))

    queue.start()
    wait_finished(queue)

    assert stranger.read_bytes() == b"user file"


def test_update_total_counts_the_bytes_of_the_files_to_replace(created, paths, file_server):
    file = served(file_server, "shape", b"new" * 50)
    queue = make(created, paths, UpdatePlan(download=(file,)))

    assert queue.snapshot().total_bytes == file.size


def test_adopt_pins_records_pins_without_unfinishing_any_step():
    old = engine_pins(manifest_of(), "linux-x86_64")
    new = engine_pins(manifest_of(torch="torch==2.12.0"), "linux-x86_64")
    done = frozenset({"uv", "python", "venv", "torch", "comfyui"})
    state = InstallState(done, pins={"python": old["python"], "torch": old["torch"]})

    adopted = adopt_pins(state, new)

    assert adopted.done == done
    assert adopted.pins["torch"] == old["torch"]
    assert adopted.pins["uv"] == new["uv"]
    assert adopted.pins["comfyui"] == new["comfyui"]
